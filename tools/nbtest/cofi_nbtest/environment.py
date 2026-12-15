"""Runtime mode and reproducible environment provenance for one nbtest command."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import site
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import unquote, urlparse

from cofi_nbtest.fileio import atomic_write_text

ENVIRONMENT_SCHEMA_VERSION = 1
ENVIRONMENT_RELATIVE = Path("tools") / "nbtest" / "state" / "environment.json"
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "PYTHONHASHSEED",
)


class RuntimeContextError(Exception):
    """The requested runtime mode is invalid or incomplete."""


@dataclass(frozen=True)
class RuntimeContext:
    mode: str
    image_path: Optional[str]
    environment_id: str
    environment: Dict[str, Any]


def _run_git(path: Path, *args: str) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(path), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def _run_git_bytes(path: Path, *args: str) -> Optional[bytes]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(path), *args], check=True, capture_output=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout


def _git_provenance(path: Path) -> Dict[str, Any]:
    commit = _run_git(path, "rev-parse", "HEAD")
    dirty_output = _run_git(path, "status", "--porcelain")
    return {
        "path": str(path.resolve()),
        "commit": commit,
        "dirty": None if dirty_output is None else bool(dirty_output),
    }


def _scoped_source_git(source: Path, package_dir: Path) -> Dict[str, Any]:
    """Fingerprint only the imported cofi package in an editable checkout."""
    scope = package_dir.resolve().relative_to(source.resolve()).as_posix()
    commit = _run_git(source, "rev-parse", "HEAD")
    status = _run_git_bytes(source, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", scope)
    result: Dict[str, Any] = {
        "path": str(source.resolve()),
        "scope": scope,
        "commit": commit,
        "dirty": None if status is None else bool(status),
        "dirty_files": [],
        "dirty_file_count": 0,
        "dirty_digest": None,
    }
    if status is None or commit is None:
        return result
    entries = [item for item in status.split(b"\0") if item]
    names = set()
    index = 0
    while index < len(entries):
        item = entries[index]
        if len(item) >= 4:
            names.add(item[3:].decode("utf-8", errors="surrogateescape"))
            if b"R" in item[:2] or b"C" in item[:2]:
                index += 1
                if index < len(entries):
                    names.add(entries[index].decode("utf-8", errors="surrogateescape"))
        index += 1
    names = sorted(names)
    result["dirty_files"] = names[:20]
    result["dirty_file_count"] = len(names)
    if not status:
        return result
    diff = _run_git_bytes(source, "diff", "HEAD", "--binary", "--", scope)
    untracked = _run_git_bytes(source, "ls-files", "-z", "--others", "--exclude-standard", "--", scope)
    if diff is None or untracked is None:
        raise RuntimeContextError("cannot fingerprint dirty editable cofi source")
    digest = hashlib.sha256(b"nbtest-dirty-cofi-v1\0")
    digest.update(diff)
    digest.update(b"\0")
    for raw_path in sorted(item for item in untracked.split(b"\0") if item):
        path = source / raw_path.decode("utf-8", errors="surrogateescape")
        try:
            file_hash = hashlib.sha256()
            if path.is_symlink():
                file_hash.update(os.readlink(path).encode("utf-8", errors="surrogateescape"))
            else:
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        file_hash.update(chunk)
        except OSError as exc:
            raise RuntimeContextError(f"cannot fingerprint dirty cofi file {path}: {exc}") from None
        digest.update(raw_path)
        digest.update(b"\0")
        digest.update(file_hash.digest())
        digest.update(b"\0")
    result["dirty_digest"] = digest.hexdigest()
    return result


def _canonical_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _os_release() -> Dict[str, str]:
    try:
        release = platform.freedesktop_os_release()
    except (AttributeError, OSError, ValueError):
        return {}
    return {
        key: release[key]
        for key in ("ID", "ID_LIKE", "NAME", "VERSION_ID", "PRETTY_NAME")
        if key in release
    }


def _packages() -> Dict[str, Dict[str, Any]]:
    entries = []
    for distribution in importlib.metadata.distributions():
        try:
            name = distribution.metadata.get("Name")
            if not name:
                continue
            item: Dict[str, Any] = {"version": distribution.version}
        except (OSError, UnicodeError):
            continue
        try:
            direct_url_text = distribution.read_text("direct_url.json")
            if direct_url_text:
                direct_url = json.loads(direct_url_text)
                vcs_info = direct_url.get("vcs_info") if isinstance(direct_url, dict) else None
                if isinstance(vcs_info, dict):
                    item["vcs_info"] = {
                        key: vcs_info.get(key)
                        for key in ("vcs", "commit_id", "requested_revision")
                    }
        except (json.JSONDecodeError, OSError, UnicodeError):
            pass
        entries.append((_canonical_name(name), item))
    # Canonical-name collisions are broken deterministically without retaining installation paths.
    entries.sort(key=lambda entry: (entry[0], json.dumps(entry[1], sort_keys=True)))
    return dict(entries)


def _cofi_provenance() -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "version": None,
        "installation": None,
        "source_path": None,
        "source_git": None,
    }
    try:
        distribution = importlib.metadata.distribution("cofi")
    except importlib.metadata.PackageNotFoundError:
        return result

    try:
        result["version"] = distribution.version
        direct_url_text = distribution.read_text("direct_url.json")
    except (OSError, UnicodeError):
        return result
    if not direct_url_text:
        return result
    try:
        direct_url = json.loads(direct_url_text)
    except json.JSONDecodeError:
        return result
    if not isinstance(direct_url, dict):
        return result

    dir_info = direct_url.get("dir_info")
    dir_info = dir_info if isinstance(dir_info, dict) else {}
    result["installation"] = {
        "editable": bool(dir_info.get("editable")),
        "vcs_info": direct_url.get("vcs_info"),
    }
    url = direct_url.get("url")
    if isinstance(url, str) and url.startswith("file:"):
        parsed = urlparse(url)
        source = Path(unquote(parsed.path))
        if source.exists():
            result["source_path"] = str(source.resolve())
            if dir_info.get("editable"):
                spec = importlib.util.find_spec("cofi")
                origin = Path(spec.origin).resolve() if spec is not None and spec.origin else None
                if origin is None or not origin.is_relative_to(source.resolve()):
                    raise RuntimeContextError("cannot locate the imported cofi package within its editable source")
                result["source_git"] = _scoped_source_git(source, origin.parent)
    return result


def _threading() -> Dict[str, Any]:
    pools = []
    pool_error = None
    try:
        import numpy

        numpy.dot(numpy.ones(1), numpy.ones(1))
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_info

        pools = threadpool_info()
    except Exception as exc:
        pool_error = type(exc).__name__
    pools.sort(
        key=lambda pool: tuple(
            str(pool.get(key, ""))
            for key in ("user_api", "internal_api", "prefix", "version", "filepath")
        )
    )
    return {
        "environment": {name: os.environ.get(name) for name in THREAD_ENV_VARS},
        "pools": pools,
        "pool_error": pool_error,
    }


def _matplotlib() -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "version": None,
        "backend": None,
        "freetype": None,
        "default_font": None,
        "error": None,
    }
    try:
        import matplotlib
        from matplotlib import font_manager, ft2font
    except Exception as exc:
        result["error"] = type(exc).__name__
        return result

    families = list(matplotlib.rcParams.get("font.family", []))
    default_font: Dict[str, Any] = {
        "families": families,
        "name": None,
        "path": None,
        "sha256": None,
        "error": None,
    }
    try:
        font_path = font_manager.findfont(font_manager.FontProperties())
        default_font["path"] = font_path
        default_font["sha256"] = hashlib.sha256(Path(font_path).read_bytes()).hexdigest()
        default_font["name"] = font_manager.FontProperties(fname=font_path).get_name()
    except Exception as exc:
        default_font["error"] = type(exc).__name__
    result.update(
        {
            "version": matplotlib.__version__,
            "backend": str(matplotlib.get_backend()),
            "freetype": getattr(ft2font, "__freetype_version__", None),
            "default_font": default_font,
        }
    )
    return result


def _stable_threading(threading: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("user_api", "internal_api", "num_threads", "prefix", "version", "architecture")
    pools = [
        {key: pool.get(key) for key in keys}
        for pool in threading.get("pools", [])
        if isinstance(pool, dict)
    ]
    pools.sort(key=lambda pool: tuple(str(pool.get(key, "")) for key in keys))
    return {
        "environment": threading.get("environment", {}),
        "pools": pools,
        "pool_error": threading.get("pool_error"),
    }


def _stable_matplotlib(matplotlib: Dict[str, Any]) -> Dict[str, Any]:
    default_font = matplotlib.get("default_font")
    default_font = default_font if isinstance(default_font, dict) else {}
    return {
        "version": matplotlib.get("version"),
        "freetype": matplotlib.get("freetype"),
        "default_font": {
            key: default_font.get(key)
            for key in ("families", "name", "sha256", "error")
        },
        "error": matplotlib.get("error"),
    }


def _stable_packages(packages: Dict[str, Any]) -> Dict[str, Any]:
    stable = {}
    for name, package in packages.items():
        if not isinstance(package, dict):
            continue
        item: Dict[str, Any] = {"version": package.get("version")}
        vcs_info = package.get("vcs_info")
        if isinstance(vcs_info, dict):
            item["vcs_info"] = {
                key: vcs_info.get(key)
                for key in ("vcs", "commit_id")
            }
        stable[name] = item
    return stable


def _stable_cofi(cofi: Dict[str, Any]) -> Dict[str, Any]:
    installation = cofi.get("installation")
    installation = installation if isinstance(installation, dict) else {}
    vcs_info = installation.get("vcs_info")
    vcs_info = vcs_info if isinstance(vcs_info, dict) else {}
    source_git = cofi.get("source_git")
    source_git = source_git if isinstance(source_git, dict) else {}
    source_stable = {
        "commit": source_git.get("commit"),
        "dirty": source_git.get("dirty"),
    }
    if source_git.get("dirty") is True:
        source_stable["dirty_digest"] = source_git.get("dirty_digest")
    return {
        "version": cofi.get("version"),
        "editable": installation.get("editable"),
        "vcs": {
            key: vcs_info.get(key)
            for key in ("vcs", "commit_id")
        },
        "source_git": source_stable,
    }


def fingerprint_components(environment: Dict[str, Any]) -> Dict[str, Any]:
    """Fields used by the stable ID and by human-readable reference comparisons."""
    os_release = environment["system"].get("os_release")
    os_release = os_release if isinstance(os_release, dict) else {}
    return {
        "schema_version": environment["schema_version"],
        "python": {
            "implementation": environment["python"]["implementation"],
            "version": environment["python"]["version"],
        },
        "system": {
            "system": environment["system"].get("system"),
            "distribution": os_release.get("ID"),
            "family": os_release.get("ID_LIKE"),
            "machine": environment["system"].get("machine"),
        },
        "packages": _stable_packages(environment["packages"]),
        "cofi": _stable_cofi(environment["cofi"]),
        "threading": _stable_threading(environment["threading"]),
        "matplotlib": _stable_matplotlib(environment["matplotlib"]),
    }


def _environment_id(environment: Dict[str, Any]) -> str:
    stable = fingerprint_components(environment)
    encoded = json.dumps(stable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "env-" + hashlib.sha256(encoded).hexdigest()[:12]


def collect_runtime_context(root: Path) -> RuntimeContext:
    mode = os.environ.get("NBTEST_MODE", "local")
    if mode not in {"local", "image"}:
        raise RuntimeContextError(f"invalid NBTEST_MODE {mode!r}; expected 'local' or 'image'")
    image_path = os.environ.get("NBTEST_IMAGE_PATH") if mode == "image" else None
    image_sha256 = os.environ.get("NBTEST_IMAGE_SHA256") if mode == "image" else None
    if mode == "image" and not image_path:
        raise RuntimeContextError("NBTEST_MODE=image requires NBTEST_IMAGE_PATH")
    if mode == "image" and not (isinstance(image_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", image_sha256)):
        raise RuntimeContextError("NBTEST_MODE=image requires a SIF SHA-256 from the ./nbtest wrapper")

    uname = platform.uname()
    matplotlib_info = _matplotlib()
    threading_info = _threading()
    environment: Dict[str, Any] = {
        "schema_version": ENVIRONMENT_SCHEMA_VERSION,
        "mode": mode,
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "executable": sys.executable,
            "prefix": sys.prefix,
            "user_site_enabled": site.ENABLE_USER_SITE,
            "user_base": site.getuserbase(),
            "user_site": site.getusersitepackages(),
        },
        "system": {
            "system": uname.system,
            "release": uname.release,
            "version": uname.version,
            "machine": uname.machine,
            "processor": uname.processor,
            "cpu_count": os.cpu_count(),
            "os_release": _os_release(),
        },
        "container": {
            "is_apptainer": bool(os.environ.get("APPTAINER_CONTAINER")),
            "image_path": image_path,
            "sif_sha256": image_sha256,
            "apptainer_container": os.environ.get("APPTAINER_CONTAINER"),
            "apptainer_name": os.environ.get("APPTAINER_NAME"),
        },
        "repository": _git_provenance(Path(root)),
        "cofi": _cofi_provenance(),
        "packages": _packages(),
        "threading": threading_info,
        "matplotlib": matplotlib_info,
    }
    environment_id = _environment_id(environment)
    environment["environment_id"] = environment_id
    return RuntimeContext(mode, image_path, environment_id, environment)


def write_environment(root: Path, environment: Dict[str, Any]) -> Path:
    path = Path(root) / ENVIRONMENT_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(environment, indent=2, sort_keys=True) + "\n")
    return path
