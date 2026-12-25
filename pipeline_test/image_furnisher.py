"""Place selected catalog product images into a cleaned room image."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from action.actions import normalize_category


def _find_product_image(item: dict[str, Any], project_root: Path) -> Path:
    for key in ("Image_path", "Image", "image_path"):
        value = item.get(key)
        if not value:
            continue
        image_path = Path(str(value))
        if not image_path.is_absolute():
            image_path = project_root / image_path
        if image_path.is_file():
            return image_path

    product = item.get("Product_id") or item.get("Name") or "unknown product"
    raise FileNotFoundError(f"Không tìm thấy ảnh catalog cho sản phẩm {product}.")


def _load_product(path: Path) -> Image.Image:
    with Image.open(path) as source:
        rgba = np.asarray(source.convert("RGBA")).copy()

    if np.all(rgba[:, :, 3] == 255):
        rgb = rgba[:, :, :3]
        near_white = (rgb.min(axis=2) > 235) & ((rgb.max(axis=2) - rgb.min(axis=2)) < 20)
        count, labels = cv2.connectedComponents(near_white.astype(np.uint8), connectivity=8)
        if count > 1:
            border_labels = np.unique(np.concatenate((
                labels[0, :],
                labels[-1, :],
                labels[:, 0],
                labels[:, -1],
            )))
            background = np.isin(labels, border_labels) & near_white
            if np.count_nonzero(~background) >= rgba.shape[0] * rgba.shape[1] * 0.01:
                rgba[background, 3] = 0

    alpha = rgba[:, :, 3]
    ys, xs = np.nonzero(alpha > 0)
    if len(xs) == 0:
        raise ValueError(f"Ảnh sản phẩm không có vùng nhìn thấy: {path}")
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return Image.fromarray(rgba, mode="RGBA")


def _removed_names(removed_items: list[str]) -> set[str]:
    return {
        str(name).strip().split(" (", 1)[0].lower()
        for name in removed_items
        if str(name).strip()
    }


def _find_slot(
    category: str,
    room_objects: list[dict[str, Any]],
    removed_names: set[str],
    used_slots: set[int],
) -> tuple[int, dict[str, Any]] | None:
    if not removed_names:
        return None

    for index, obj in enumerate(room_objects):
        name = str(obj.get("ten") or obj.get("loai") or "").strip()
        if index in used_slots or name.lower() not in removed_names:
            continue
        if normalize_category(str(obj.get("loai") or name)) == category:
            return index, obj
    return None


def _fit_to_box(image: Image.Image, box_width: int, box_height: int) -> Image.Image:
    scale = min(box_width / image.width, box_height / image.height)
    size = (
        max(1, round(image.width * scale)),
        max(1, round(image.height * scale)),
    )
    return image.resize(size, Image.Resampling.LANCZOS)


def _place_in_slot(
    canvas: Image.Image,
    product: Image.Image,
    bbox: list[float],
    reference_size: tuple[int, int],
) -> None:
    ref_width, ref_height = reference_size
    canvas_width, canvas_height = canvas.size
    x1, y1, x2, y2 = bbox
    left = round(x1 * canvas_width / ref_width)
    top = round(y1 * canvas_height / ref_height)
    right = round(x2 * canvas_width / ref_width)
    bottom = round(y2 * canvas_height / ref_height)
    left = max(0, min(canvas_width - 1, left))
    top = max(0, min(canvas_height - 1, top))
    right = max(left + 1, min(canvas_width, right))
    bottom = max(top + 1, min(canvas_height, bottom))

    fitted = _fit_to_box(product, right - left, bottom - top)
    x = left + (right - left - fitted.width) // 2
    y = top + (bottom - top - fitted.height) // 2
    canvas.alpha_composite(fitted, (x, y))


def generate_furnished_image(
    cleaned_image: str | Path,
    layout_reference: str | Path,
    selected_items: list[dict[str, Any]],
    room_objects: list[dict[str, Any]],
    removed_items: list[str],
    output_path: str | Path,
    project_root: str | Path,
) -> Path:
    """Create a 2D furniture preview, replacing removed slots where categories match."""
    cleaned_path = Path(cleaned_image)
    reference_path = Path(layout_reference)
    output = Path(output_path)
    root = Path(project_root)

    if not cleaned_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh đã làm sạch: {cleaned_path}")
    if not reference_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh bố cục tham chiếu: {reference_path}")

    with Image.open(cleaned_path) as source:
        canvas = source.convert("RGBA")
    with Image.open(reference_path) as reference:
        reference_size = reference.size

    removed = _removed_names(removed_items or [])
    used_slots: set[int] = set()
    unplaced: list[Image.Image] = []

    for candidate in selected_items:
        item = candidate.get("item") or {}
        product_path = _find_product_image(item, root)
        product = _load_product(product_path)
        category = normalize_category(str(item.get("Category") or ""))
        match = _find_slot(category, room_objects or [], removed, used_slots)

        if match is None:
            unplaced.append(product)
            continue

        index, slot = match
        bbox = slot.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            unplaced.append(product)
            continue
        _place_in_slot(canvas, product, bbox, reference_size)
        used_slots.add(index)

    if unplaced:
        width, height = canvas.size
        max_width = max(1, round(width * 0.18))
        max_height = max(1, round(height * 0.22))
        gap = width / (len(unplaced) + 1)
        for index, product in enumerate(unplaced, start=1):
            fitted = _fit_to_box(product, max_width, max_height)
            x = round(gap * index - fitted.width / 2)
            x = max(0, min(width - fitted.width, x))
            y = max(0, height - fitted.height - round(height * 0.04))
            canvas.alpha_composite(fitted, (x, y))

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output, format="PNG")
    return output
