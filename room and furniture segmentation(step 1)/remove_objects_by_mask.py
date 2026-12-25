from __future__ import annotations

import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import json
import re
import warnings
from pathlib import Path

import cv2
import numpy as np

_INPAINT_PIPE = None
_LOADED_MODEL_ID = None

# Bản đồ ngữ cảnh kiến trúc trống theo từng loại phòng (tuyệt đối không nhắc tên đồ vật/bedroom để tránh SDXL tự vẽ lại giường)
ROOM_BACKGROUND_PROMPTS = {
    "bep": (
        "bare empty modern luxury kitchen floor and background cabinets, "
        "continuous clean marble tile floor with straight geometric border lines, "
        "continuous lower kitchen cabinetry and countertop in background, "
        "photorealistic architectural photography, natural indoor lighting, sharp straight lines"
    ),
    "phong_khach": (
        "bare empty open floor space and clean wall background, "
        "continuous clean hardwood or tile flooring, clean wall baseboard, "
        "uninhabited empty interior architecture, photorealistic photography, natural lighting"
    ),
    "phong_ngu": (
        "completely empty room with bare glossy porcelain tile floor and empty marble wall paneling, "
        "vast open empty floor space, clean straight floor tile grout lines, no rug, no carpet, "
        "uninhabited vacant interior architecture, photorealistic architectural photography"
    ),
    "phong_tam": (
        "bare empty modern luxury bathroom tile floor and wall background, "
        "continuous clean marble tiles, photorealistic interior photography"
    ),
    "phong_an": (
        "bare empty open floor space and clean wall background, "
        "continuous clean flooring with straight border lines, photorealistic interior photography"
    ),
}

DEFAULT_BG_PROMPT = (
    "bare empty open room floor and clean wall background, continuous seamless flooring, "
    "uninhabited vacant interior architecture, photorealistic photography, sharp straight lines"
)

NEGATIVE_PROMPT = (
    "bed, mattress, headboard, pillow, pillows, blanket, duvet, bedsheet, bedframe, bench, ottoman, "
    "furniture, table, kitchen island, desk, chair, stool, sofa, object, clutter, "
    "decoration, vase, shadow, dark stain, smudge, blurry, gray patch, distorted lines, "
    "crooked tiles, artifacts, low quality, cartoon, 3d render"
)

SYNONYM_MAP = {
    "giường": "bed",
    "giuong": "bed",
    "giường ngủ": "bed",
    "chiếc giường": "bed",
    "cái giường": "bed",
    "bàn": "table",
    "ban": "table",
    "bàn đảo": "table",
    "bàn ăn": "table",
    "bàn trà": "table",
    "bàn làm việc": "table",
    "ghế": "chair#stool",
    "ghe": "chair#stool",
    "ghế đôn": "chair#stool",
    "ghế bar": "chair#stool",
    "sofa": "sofa",
    "ghế sofa": "sofa",
    "tủ": "cabinet#shelf",
    "kệ": "cabinet#shelf",
    "tủ đầu giường": "cabinet#shelf",
    "đèn": "lamp",
    "đèn ngủ": "lamp",
    "rèm": "curtain",
    "cây": "plant",
    "cửa": "door",
    "đồ trang trí": "decoration",
}


def cleanup_memory(unload_pipe: bool = False) -> None:
    """Giải phóng RAM và VRAM GPU sau mỗi lần xử lý ảnh."""
    global _INPAINT_PIPE, _LOADED_MODEL_ID
    import torch

    if unload_pipe and _INPAINT_PIPE is not None:
        del _INPAINT_PIPE
        _INPAINT_PIPE = None
        _LOADED_MODEL_ID = None

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _get_diffusion_pipe(model_id: str):
    """Khởi tạo và cache pipeline Diffusion Inpainting, tối ưu bộ nhớ cho GPU 6GB VRAM."""
    global _INPAINT_PIPE, _LOADED_MODEL_ID
    import torch
    from diffusers import AutoPipelineForInpainting

    if _INPAINT_PIPE is not None and _LOADED_MODEL_ID == model_id:
        return _INPAINT_PIPE

    has_cuda = torch.cuda.is_available()
    if has_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    dtype = torch.float16 if has_cuda else torch.float32
    kwargs = {"torch_dtype": dtype}
    if has_cuda and "xl" in model_id.lower():
        kwargs["variant"] = "fp16"

    try:
        pipe = AutoPipelineForInpainting.from_pretrained(model_id, **kwargs)
    except Exception:
        kwargs.pop("variant", None)
        pipe = AutoPipelineForInpainting.from_pretrained(model_id, **kwargs)

    if has_cuda:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb <= 8.5 and hasattr(pipe, "enable_sequential_cpu_offload"):
            pipe.enable_sequential_cpu_offload()
        elif vram_gb <= 12.0 and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to("cuda")

        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("max")
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
    else:
        pipe = pipe.to("cpu")

    pipe.set_progress_bar_config(disable=False)
    _INPAINT_PIPE = pipe
    _LOADED_MODEL_ID = model_id
    return _INPAINT_PIPE


_LAMA_MODEL = None


def _get_lama_model():
    global _LAMA_MODEL
    if _LAMA_MODEL is None:
        from simple_lama_inpainting import SimpleLama
        _LAMA_MODEL = SimpleLama()
    return _LAMA_MODEL


def _diffusion_inpaint(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    room_type: str = "",
    model_id: str = "lama",
    steps: int = 20,
    guidance_scale: float = 7.5,
    seed: int = 42,
) -> np.ndarray:
    """
    Xóa vật thể theo đúng vùng mask bằng LaMa (Large Mask Inpainting),
    không phóng to mask thành hình chữ nhật toàn cục để tránh lẹm sang vùng nền/vật thể khác.
    """
    from PIL import Image

    orig_h, orig_w = image_bgr.shape[:2]

    # Chỉ dùng đúng mask đã được xử lý và trừ vùng preserve ở bước trước
    work_mask = np.where(mask > 127, 255, 0).astype(np.uint8)

    # Chạy LaMa để phục hồi liền mạch phần nền bị che khuất phía sau vật thể
    lama = _get_lama_model()
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    res_pil = lama(Image.fromarray(img_rgb), Image.fromarray(work_mask))
    result_bgr = cv2.cvtColor(np.asarray(res_pil), cv2.COLOR_RGB2BGR)
    result_bgr = cv2.resize(result_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

    # Hòa trộn mượt đường biên rất mảnh với ảnh gốc để không lẹm ra ngoài mask
    soft_mask = cv2.GaussianBlur(work_mask, (7, 7), 0).astype(np.float32) / 255.0
    core_mask = (work_mask > 127).astype(np.float32)
    alpha = np.maximum(soft_mask, core_mask)[..., None]

    blended = result_bgr.astype(np.float32) * alpha + image_bgr.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _fix_inverted_mask(mask_gray: np.ndarray) -> np.ndarray:
    """Tự động phát hiện nếu mask bị đảo ngược (nền trắng 255, vật thể đen 0) và lật lại."""
    h, w = mask_gray.shape[:2]
    corners = [
        mask_gray[0:10, 0:10],
        mask_gray[0:10, max(0, w - 10):w],
        mask_gray[max(0, h - 10):h, 0:10],
        mask_gray[max(0, h - 10):h, max(0, w - 10):w],
    ]
    white_corners = sum(1 for c in corners if np.mean(c) > 127)
    white_ratio = float(np.mean(mask_gray > 127))

    if white_corners >= 3 and white_ratio > 0.55:
        return 255 - mask_gray
    return mask_gray


def _fill_internal_holes(mask: np.ndarray) -> np.ndarray:
    """Lấp đầy các lỗ hổng nằm kín bên trong vùng mask (ví dụ gối/chăn trên giường)."""
    h, w = mask.shape[:2]
    flood = mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if flood[seed[1], seed[0]] == 0:
            cv2.floodFill(flood, ff_mask, seed, 128)
    holes = (flood == 0).astype(np.uint8) * 255
    return cv2.bitwise_or(mask, holes)


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _to_target_set(items: list[str] | set[str] | tuple[str, ...] | None) -> set[str]:
    if not items:
        return set()
    result = set()
    for x in items:
        key = _norm_key(str(x))
        if not key:
            continue
        result.add(key)
        if key in SYNONYM_MAP:
            result.add(SYNONYM_MAP[key])
    return result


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
    dilate_px: int = 10,
    bottom_shadow_px: int = 6,
    auto_preserve_others: bool = True,
    model_id: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    steps: int = 22,
    guidance_scale: float = 7.5,
    seed: int = 42,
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

    all_keywords = {"all", "tat ca", "tất cả", "toàn bộ", "toan bo"}
    if (remove and not (_to_target_set(remove) & all_keywords)) or replace or preserve:
        mode = "partial_edit"

    remove_targets = _to_target_set(remove)
    replace_targets = _to_target_set(replace)
    preserve_targets = _to_target_set(preserve)
    masks_by_name = masks_by_name or {}

    removal_mask = np.zeros((height, width), dtype=np.uint8)
    preserve_mask = np.zeros((height, width), dtype=np.uint8)
    removed_items: list[str] = []
    preserved_items: list[str] = []
    mask_sources: dict[str, str] = {}
    other_objects: list[tuple[str, str, np.ndarray, str]] = []

    for obj in entry.get("danh_sach", []):
        ten = str(obj.get("ten", ""))
        loai = str(obj.get("loai", ""))
        ten_k = _norm_key(ten)
        loai_k = _norm_key(loai)

        mask_file = _resolve_mask_file(obj.get("mask_path"), mask_base_dir, image_path, out_dir)

        if ten in masks_by_name:
            raw_m = _fix_inverted_mask(masks_by_name[ten].astype(np.uint8))
            obj_mask = cv2.resize(raw_m, (width, height), interpolation=cv2.INTER_NEAREST)
            obj_mask = np.where(obj_mask > 127, 255, 0).astype(np.uint8)
            mask_sources[ten] = "memory"
        elif mask_file is not None:
            loaded = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            if loaded is None:
                obj_mask = bbox_to_mask(obj["bbox"], height, width)
                mask_sources[ten] = "bbox_fallback"
            else:
                loaded = _fix_inverted_mask(loaded)
                obj_mask = cv2.resize(loaded, (width, height), interpolation=cv2.INTER_NEAREST)
                obj_mask = np.where(obj_mask > 127, 255, 0).astype(np.uint8)
                mask_sources[ten] = str(mask_file)
        else:
            obj_mask = bbox_to_mask(obj["bbox"], height, width)
            mask_sources[ten] = "bbox_fallback"

        is_removed = mode == "full_redesign" or (
            ten_k in remove_targets or loai_k in remove_targets
        )
        if not is_removed and include_replace_in_removal and mode != "full_redesign":
            is_removed = ten_k in replace_targets or loai_k in replace_targets

        if is_removed:
            if mask_sources[ten] == "bbox_fallback":
                warnings.warn(
                    f"CẢNH BÁO: '{ten}' đang dùng bbox hình chữ nhật thay vì segmentation mask.",
                    UserWarning,
                )
            close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            obj_mask = cv2.morphologyEx(obj_mask, cv2.MORPH_CLOSE, close_kernel)
            removal_mask = cv2.bitwise_or(removal_mask, obj_mask)
            removed_items.append(ten)
        else:
            other_objects.append((ten, loai, obj_mask, mask_sources[ten]))

    if np.any(removal_mask > 0):
        removal_mask = _fill_internal_holes(removal_mask)

    removal_dilated_check = cv2.dilate(
        removal_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    for ten, loai, obj_mask, src in other_objects:
        ten_k = _norm_key(ten)
        loai_k = _norm_key(loai)
        is_explicit_preserve = (
            mode != "full_redesign"
            and (ten_k in preserve_targets or loai_k in preserve_targets)
        )

        obj_area = np.count_nonzero(obj_mask)
        overlap_area = np.count_nonzero(cv2.bitwise_and(obj_mask, removal_dilated_check))
        overlap_ratio = (overlap_area / obj_area) if obj_area > 0 else 0.0

        if not is_explicit_preserve and overlap_ratio > 0.70 and src != "bbox_fallback":
            removal_mask = cv2.bitwise_or(removal_mask, obj_mask)
            removed_items.append(f"{ten} (auto-attached)")
            continue

        if is_explicit_preserve or (
            auto_preserve_others and mode != "full_redesign" and src != "bbox_fallback"
        ):
            preserve_mask = cv2.bitwise_or(preserve_mask, obj_mask)
            preserved_items.append(ten)

    if dilate_px > 0 and np.any(removal_mask > 0):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        removal_mask = cv2.dilate(removal_mask, kernel, iterations=1)

    if bottom_shadow_px > 0 and np.any(removal_mask > 0):
        down_kernel = np.zeros((bottom_shadow_px * 2 + 1, 5), dtype=np.uint8)
        down_kernel[bottom_shadow_px:, :] = 1
        removal_mask = cv2.dilate(removal_mask, down_kernel, iterations=1)

    if mode != "full_redesign" and np.any(preserve_mask > 0):
        safe_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        safe_preserve = cv2.dilate(preserve_mask, safe_kernel, iterations=1)
        removal_mask = cv2.bitwise_and(removal_mask, cv2.bitwise_not(safe_preserve))

    inpaint_method = "none"
    if np.any(removal_mask > 0):
        cleaned = _diffusion_inpaint(
            image_bgr=img,
            mask=removal_mask,
            room_type=str(entry.get("phong", "")),
            model_id=model_id,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        inpaint_method = f"Diffusion ({model_id})"
    else:
        cleaned = img.copy()

    stem = image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_path = out_dir / f"{stem}_mask.png"
    cleaned_path = out_dir / f"{stem}_cleaned.png"

    cv2.imwrite(str(mask_path), removal_mask)
    cv2.imwrite(str(cleaned_path), cleaned)
    cleanup_memory(unload_pipe=False)

    return {
        "anh": image_path.name,
        "phong": entry.get("phong", ""),
        "mode": mode,
        "removed_items": removed_items,
        "preserved_items": preserved_items,
        "mask_sources": mask_sources,
        "inpaint_method": inpaint_method,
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
    json_path = base_dir / "ket_qua_test" / "ket_qua.json"
    out_dir = base_dir / "ket_qua_test" / "pre_depth"

    with open(json_path, "r", encoding="utf-8") as f:
        ket_qua = json.load(f)

    image_path = None
    entry = None
    for item in ket_qua:
        cand = base_dir / "anh_test" / item.get("anh", "")
        if cand.is_file():
            image_path = cand
            entry = item
            break

    if image_path is None or entry is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh hợp lệ nào trong {base_dir / 'anh_test'}")

    compiled_actions = {
        "mode": "partial_edit",
        "remove": ["Table"],
        "replace": [],
        "preserve": ["Chair#Stool"],
    }

    report = remove_objects_from_entry(
        image_path=image_path,
        entry=entry,
        out_dir=out_dir,
        actions=compiled_actions,
        dilate_px=24,
        bottom_shadow_px=14,
        auto_preserve_others=True,
        model_id="diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        steps=22,
        guidance_scale=7.5,
        seed=42,
        mask_base_dir=json_path.parent,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
