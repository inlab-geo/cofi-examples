"""Optional, ignored side-by-side figures for reviewing validation differences."""

from pathlib import Path
from typing import Any, Dict, Tuple

from PIL import Image, ImageChops, ImageDraw

from cofi_nbtest.references import (
    SCHEMA_VERSION,
    ReferenceError,
    _active_snapshot,
    _comparison_outputs,
    _json,
    _pair_code_cells,
    _small_thumbnail_drift,
    _staged,
    extract,
    reference_dir,
)

DIFF_ROOT = Path("tools/nbtest/diffs")


def _white_back(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def _review_panel(
    before: Image.Image, after: Image.Image, original_sizes: Tuple[Any, Any]
) -> Image.Image:
    staged_size = after.size
    shown_before = _white_back(before)
    shown_after = _white_back(after)
    before_alpha = before.getchannel("A")
    after_alpha = after.getchannel("A")
    aligned = before.size != after.size and _small_thumbnail_drift(
        original_sizes[0], original_sizes[1], before.size, after.size
    )
    if aligned:
        shown_after = shown_after.resize(before.size, Image.Resampling.LANCZOS)
        after_alpha = after_alpha.resize(before.size, Image.Resampling.LANCZOS)
    width = max(shown_before.width, shown_after.width)
    height = max(shown_before.height, shown_after.height)
    visible_before = Image.new("RGB", (width, height), "white")
    visible_after = Image.new("RGB", (width, height), "white")
    visible_before.paste(shown_before, (0, 0))
    visible_after.paste(shown_after, (0, 0))
    difference = ImageChops.difference(visible_before, visible_after)
    alpha_before = Image.new("L", (width, height), 255)
    alpha_after = Image.new("L", (width, height), 255)
    alpha_before.paste(before_alpha, (0, 0))
    alpha_after.paste(after_alpha, (0, 0))
    alpha_difference = ImageChops.difference(alpha_before, alpha_after)
    red, green, blue = difference.split()
    difference = Image.merge("RGB", (ImageChops.lighter(red, alpha_difference), green, blue))
    difference = difference.point(lambda value: min(255, value * 3))

    pad, header = 12, 42
    panel = Image.new("RGB", (3 * width + 4 * pad, height + header + pad), "white")
    draw = ImageDraw.Draw(panel)
    for index, (title, image) in enumerate((
        (f"Reference {before.width}x{before.height}", visible_before),
        (f"Staged {staged_size[0]}x{staged_size[1]}" + (" (aligned)" if aligned else ""), visible_after),
        ("Difference x3 (alpha in red)", difference),
    )):
        x = pad + index * (width + pad)
        draw.text((x, 10), title, fill="black")
        panel.paste(image, (x, header))
    return panel


def write_image_reviews(root: Path, original: Path, state: Dict[str, Any]) -> Tuple[Path, int]:
    """Write all paired figures for one trusted staged notebook, leaving inputs untouched."""
    notebook, _ = _staged(root, original, state)
    folder = reference_dir(root, original)
    metadata = _json(folder / "reference.json")
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ReferenceError(f"{folder}: unsupported reference schema")
    snapshot = _active_snapshot(folder, metadata)
    saved = _json(snapshot / "cells.json")
    previous = saved.get("cells")
    if not isinstance(previous, list):
        raise ReferenceError(f"{snapshot}: invalid cells.json")
    current, images = extract(notebook)

    destination = root / DIFF_ROOT / original.relative_to(root).with_suffix("")
    if destination.is_symlink():
        raise ReferenceError(f"{destination}: image review folder must not be a symlink")
    destination.mkdir(parents=True, exist_ok=True)
    for old_file in destination.glob("cell_*_output_*.png"):
        old_file.unlink()
    lines = [f"# Figure review: `{original.relative_to(root).as_posix()}`", ""]
    count = 0
    paired, _ = _pair_code_cells(previous, current)
    for old, new, ordinal in paired:
        before = _comparison_outputs(old.get("outputs", []))
        after = _comparison_outputs(new.get("outputs", []))
        for index, (left, right) in enumerate(zip(before, after)):
            if not left.get("image") or not right.get("image"):
                continue
            try:
                with Image.open(snapshot / left["image"]) as opened:
                    opened.load()
                    reference_image = opened.convert("RGBA")
            except OSError as exc:
                lines.extend((f"## Code cell {ordinal} (notebook cell {new['position']}), output {index}", "",
                              f"Reference image cannot be previewed: {exc}", ""))
                continue
            candidate = images[right["image"]]
            panel = _review_panel(reference_image, candidate, (left.get("size"), right.get("size")))
            name = f"cell_{new['position']}_output_{index}.png"
            panel.save(destination / name, format="PNG")
            lines.extend((f"## Code cell {ordinal} (notebook cell {new['position']}), output {index}", "",
                          f"![Reference, staged and amplified difference]({name})", ""))
            count += 1
    (destination / "index.md").write_text("\n".join(lines), encoding="utf-8")
    return destination, count
