"""Host-side mode settings for the nbtest launcher; standard library only."""

import json
import os
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "tools" / "nbtest" / ".local.json"
SCHEMA_VERSION = 1


class ConfigError(Exception):
    pass


def load():
    if not CONFIG.exists():
        return {"schema_version": SCHEMA_VERSION, "mode": "local", "image_path": None}
    try:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ConfigError("cannot read {}: {}".format(CONFIG, exc))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != SCHEMA_VERSION
        or data.get("mode") not in ("local", "image")
        or not (data.get("image_path") is None or isinstance(data.get("image_path"), str))
    ):
        raise ConfigError("{} has an unsupported mode configuration".format(CONFIG))
    return data


def save(data):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(CONFIG.parent), prefix=".local.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(str(temporary), str(CONFIG))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def image_path(value):
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() != ".sif" or not path.is_file():
        raise ConfigError("image must be an existing .sif file: {}".format(path))
    if "\n" in str(path) or "\r" in str(path):
        raise ConfigError("image path cannot contain a newline")
    return str(path)


def main(args):
    if args and args[0] not in ("mode", "selected"):
        raise ConfigError("unknown launcher command: {}".format(args[0]))
    data = load()
    if args and args[0] == "selected":
        if data["mode"] == "image":
            stored = data.get("image_path")
            if not stored:
                raise ConfigError("image mode has no image path; run ./nbtest mode image PATH.sif")
            print("image")
            print(image_path(stored))
        else:
            print("local")
        return 0

    command = args[1:] if args else []
    if not command:
        if data["mode"] == "image":
            print("image {}".format(data["image_path"]))
        else:
            print("local")
        return 0
    if command[0] == "local" and len(command) == 1:
        data["mode"] = "local"
    elif command[0] == "image" and len(command) <= 2:
        selected = None
        if len(command) == 2:
            selected = image_path(command[1])
        elif data.get("image_path"):
            try:
                selected = image_path(data["image_path"])
            except ConfigError:
                pass
        if selected is None:
            if not sys.stdin.isatty():
                raise ConfigError("no usable image saved; run ./nbtest mode image PATH.sif")
            selected = image_path(input("Apptainer image path (.sif): ").strip())
        data["image_path"] = selected
        data["mode"] = "image"
    else:
        raise ConfigError("usage: ./nbtest mode [local | image [PATH.sif]]")
    save(data)
    if data["mode"] == "image":
        print("image {}".format(data["image_path"]))
    else:
        print("local")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ConfigError, OSError, UnicodeError) as exc:
        print("nbtest: {}".format(exc), file=sys.stderr)
        sys.exit(2)
