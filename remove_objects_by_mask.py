from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _to_target_set(items: list[str] | set[str] | tuple[str, ...] | None) -> set[str]:
    if not items:
        return set()
    return {_norm_key(str(x)) for x in items if str(x).strip()}


def bbox_to_mask(bbox: list[float], height: int, width: int) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))

    mask = np.zeros((height, width), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 255
    return mask


def _resolve_mask_file(
    mask_rel: str | None,
    mask_base_dir: Path | None,
    image_path: Path,
    out_dir: Path,
) -> Path | None:
    if not mask_rel:
        return None
    cand = Path(mask_rel)
    if cand.is_absolute():
        return cand if cand.is_file() else None

    search_roots = [
        p for p in (mask_base_dir, out_dir.parent, out_dir, image_path.parent, Path(__file__).resolve().parent)
        if p is not None
    ]
    for root in search_roots:
        resolved = root / cand
        if resolved.is_file():
            return resolved
    return None


def remove_objects_from_entry(
    image_path: Path,
    entry: dict,
    out_dir: Path,
    mode: str = "partial_edit",
    remove: list[str] | None = None,
    replace: list[str] | None = None,
    preserve: list[str] | None = None,
    actions: dict | None = None,
    include_replace_in_removal: bool = False,
    dilate_px: int = 4,
    inpaint_radius: int = 5,
    masks_by_name: dict[str, np.ndarray] | None = None,
    mask_base_dir: Path | None = None,
) -> dict:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh gốc: {image_path}")

    height, width = img.shape[:2]

    if actions:
        mode = actions.get("mode", mode)
        remove = actions.get("remove", actions.get("delete", remove))
        replace = actions.get("replace", replace)
        preserve = actions.get("preserve", preserve)

    remove_targets = _to_target_set(remove)
    replace_targets = _to_target_set(replace)
    preserve_targets = _to_target_set(preserve)
    masks_by_name = masks_by_name or {}

    removal_mask = np.zeros((height, width), dtype=np.uint8)
    preserve_mask = np.zeros((height, width), dtype=np.uint8)
    removed_items: list[str] = []
    preserved_items: list[str] = []
    mask_sources: dict[str, str] = {}

    for obj in entry.get("danh_sach", []):
        ten = str(obj.get("ten", ""))
        loai = str(obj.get("loai", ""))
        ten_k = _norm_key(ten)
        loai_k = _norm_key(loai)

        mask_file = _resolve_mask_file(obj.get("mask_path"), mask_base_dir, image_path, out_dir)

        if ten in masks_by_name:
            obj_mask = cv2.resize(
                masks_by_name[ten].astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            obj_mask = np.where(obj_mask > 0, 255, 0).astype(np.uint8)
            mask_sources[ten] = "memory"
        elif mask_file is not None:
            loaded = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            if loaded is None:
                obj_mask = bbox_to_mask(obj["bbox"], height, width)
                mask_sources[ten] = "bbox_fallback"
            else:
                obj_mask = cv2.resize(loaded, (width, height), interpolation=cv2.INTER_NEAREST)
                obj_mask = np.where(obj_mask > 127, 255, 0).astype(np.uint8)
                mask_sources[ten] = str(mask_file)
        else:
            obj_mask = bbox_to_mask(obj["bbox"], height, width)
            mask_sources[ten] = "bbox_fallback"

        is_preserved = (
            mode != "full_redesign"
            and (ten_k in preserve_targets or loai_k in preserve_targets)
        )
        if is_preserved:
            preserve_mask = cv2.bitwise_or(preserve_mask, obj_mask)
            preserved_items.append(ten)
            continue

        is_removed = mode == "full_redesign" or (
            ten_k in remove_targets or loai_k in remove_targets
        )
        if not is_removed and include_replace_in_removal and mode != "full_redesign":
            is_removed = ten_k in replace_targets or loai_k in replace_targets

        if is_removed:
            removal_mask = cv2.bitwise_or(removal_mask, obj_mask)
            removed_items.append(ten)

    if dilate_px > 0 and np.any(removal_mask > 0):
        kernel = np.ones((dilate_px, dilate_px), np.uint8)
        removal_mask = cv2.dilate(removal_mask, kernel, iterations=1)

    if mode != "full_redesign" and np.any(preserve_mask > 0):
        removal_mask = cv2.bitwise_and(removal_mask, cv2.bitwise_not(preserve_mask))

    cleaned = cv2.inpaint(
        img, removal_mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA
    )

    stem = image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_path = out_dir / f"{stem}_mask.png"
    cleaned_path = out_dir / f"{stem}_cleaned.png"

    cv2.imwrite(str(mask_path), removal_mask)
    cv2.imwrite(str(cleaned_path), cleaned)

    return {
        "anh": image_path.name,
        "mode": mode,
        "removed_items": removed_items,
        "preserved_items": preserved_items,
        "mask_sources": mask_sources,
        "mask_path": str(mask_path),
        "cleaned_path": str(cleaned_path),
    }


def _find_entry(ket_qua: list[dict], image_name: str) -> dict:
    for item in ket_qua:
        if item.get("anh") == image_name:
            return item
    raise KeyError(f"Không tìm thấy '{image_name}' trong ket_qua.json")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    image_path = base_dir / "anh_test" / "istockphoto-2154673559-612x612.jpg"
    if not image_path.is_file():
        image_path = base_dir / "istockphoto-1990444472-612x612.webp"

    json_path = base_dir / "ket_qua_test" / "ket_qua.json"
    out_dir = base_dir / "ket_qua_test" / "pre_depth"

    with open(json_path, "r", encoding="utf-8") as f:
        ket_qua = json.load(f)

    entry = _find_entry(ket_qua, image_path.name)

    compiled_actions = {
        "mode": "partial_edit",
        "remove": ["Chair#stool"],
        "replace": [],
        "preserve": [],
    }

    report = remove_objects_from_entry(
        image_path=image_path,
        entry=entry,
        out_dir=out_dir,
        actions=compiled_actions,
        dilate_px=4,
        mask_base_dir=json_path.parent,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))