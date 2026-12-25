"""Ghép sản phẩm nội thất mới vào ảnh phòng đã xóa đồ cũ bằng AnyDoor."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from action.actions import normalize_category


_ANYDOOR_CACHE: dict[str, Any] = {"model": None, "sampler": None, "dir": None}


def _find_product_image(item: dict, root_dir: Path) -> Path | None:
    """Tìm đường dẫn ảnh sản phẩm trong catalog."""
    for key in ("Image_path", "Image", "image_path"):
        value = item.get(key)
        if value:
            candidate = root_dir / value
            if candidate.is_file():
                return candidate
    return None


def _extract_product_mask(image_rgb: np.ndarray) -> np.ndarray:
    """Tách nền sản phẩm bằng rembg (fallback sang ngưỡng nền trắng nếu thiếu rembg)."""
    try:
        from rembg import remove

        rgba = np.asarray(remove(Image.fromarray(image_rgb)))
        if rgba.ndim == 3 and rgba.shape[2] == 4:
            mask = (rgba[:, :, 3] > 127).astype(np.uint8) * 255
            if np.any(mask > 0):
                return mask
    except Exception:
        pass

    # Fallback đơn giản: xem các pixel gần màu trắng là nền
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = np.where(gray < 245, 255, 0).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _resolve_target_mask(
    obj: dict,
    height: int,
    width: int,
    output_dir: Path,
) -> np.ndarray:
    """Lấy mask nhị phân vùng đặt đồ cũ từ mask_path hoặc bbox."""
    mask_rel = obj.get("mask_path")
    if mask_rel:
        cand = Path(mask_rel)
        if not cand.is_absolute():
            cand = output_dir / cand
        if cand.is_file():
            loaded = cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
            if loaded is not None:
                resized = cv2.resize(loaded, (width, height), interpolation=cv2.INTER_NEAREST)
                return np.where(resized > 127, 255, 0).astype(np.uint8)

    # Fallback theo bbox nếu không tìm thấy file mask
    x1, y1, x2, y2 = [int(round(v)) for v in obj["bbox"]]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    mask = np.zeros((height, width), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 255
    return mask


def _match_items_to_slots(
    step1: dict,
    analysis: dict,
    selected_items: list[dict],
    root_dir: Path,
) -> list[tuple[dict, dict, Path]]:
    """Ghép cặp (món mới, vị trí đồ cũ trong step1, đường dẫn ảnh món mới)."""
    actions = analysis.get("actions") or {}
    preferred_cats = {
        normalize_category(c)
        for c in (actions.get("replace") or []) + (actions.get("remove") or [])
    }

    slots = list(step1.get("danh_sach") or [])
    used_indices: set[int] = set()
    pairs: list[tuple[dict, dict, Path]] = []

    for cand in selected_items:
        item = cand.get("item") or {}
        img_path = _find_product_image(item, root_dir)
        if img_path is None:
            continue

        item_cat = normalize_category(str(item.get("Category") or ""))

        # Ưu tiên vị trí đồ cũ nằm trong nhóm replace/remove và cùng loại
        chosen_idx = None
        for idx, obj in enumerate(slots):
            if idx in used_indices:
                continue
            obj_cat = normalize_category(str(obj.get("loai") or ""))
            if obj_cat == item_cat and obj_cat in preferred_cats:
                chosen_idx = idx
                break

        # Nếu không có trong replace/remove, thử khớp cùng loại bất kỳ chưa dùng
        if chosen_idx is None:
            for idx, obj in enumerate(slots):
                if idx in used_indices:
                    continue
                obj_cat = normalize_category(str(obj.get("loai") or ""))
                if obj_cat == item_cat:
                    chosen_idx = idx
                    break

        if chosen_idx is not None:
            used_indices.add(chosen_idx)
            pairs.append((item, slots[chosen_idx], img_path))

    return pairs


def _find_anydoor_checkpoint(anydoor_dir: Path) -> Path | None:
    ckpt_dir = anydoor_dir / "checkpoints"
    for name in (
        "epoch=1-step=8687-pruned.ckpt",
        "epoch=1-step=8687.ckpt",
    ):
        cand = ckpt_dir / name
        if cand.is_file():
            return cand
    if ckpt_dir.is_dir():
        ckpts = sorted(ckpt_dir.glob("*.ckpt"))
        if ckpts:
            return ckpts[0]
    return None


def _ensure_anydoor_loaded(anydoor_dir: Path):
    """Nạp model AnyDoor đúng 1 lần (ưu tiên GPU CUDA trên Colab)."""
    import torch

    if _ANYDOOR_CACHE["model"] is not None and _ANYDOOR_CACHE["dir"] == str(anydoor_dir):
        return _ANYDOOR_CACHE["model"], _ANYDOOR_CACHE["sampler"], _ANYDOOR_CACHE["device"]

    if not anydoor_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục AnyDoor tại {anydoor_dir}. "
            "Hãy chạy Cell 4 trong InteriorAI_Colab.ipynb để tải AnyDoor và checkpoint."
        )

    ckpt_path = _find_anydoor_checkpoint(anydoor_dir)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"Không tìm thấy file checkpoint (.ckpt) trong {anydoor_dir / 'checkpoints'}."
        )

    dinov2_path = anydoor_dir / "checkpoints" / "dinov2_vitg14_pretrain.pth"
    if not dinov2_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint DINOv2 tại {dinov2_path}.")

    if str(anydoor_dir) not in sys.path:
        sys.path.insert(0, str(anydoor_dir))

    orig_cwd = os.getcwd()
    try:
        os.chdir(str(anydoor_dir))
        from cldm.ddim_hacked import DDIMSampler
        from cldm.model import create_model, load_state_dict

        config_path = anydoor_dir / "configs" / "demo.yaml"
        if not config_path.is_file():
            config_path = anydoor_dir / "configs" / "anydoor.yaml"

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = create_model(str(config_path)).cpu()
        model.load_state_dict(load_state_dict(str(ckpt_path), location=device))
        model = model.to(device)
        model.eval()
        sampler = DDIMSampler(model)
    finally:
        os.chdir(orig_cwd)

    _ANYDOOR_CACHE.update({
        "model": model,
        "sampler": sampler,
        "device": device,
        "dir": str(anydoor_dir),
    })
    return model, sampler, device


def _run_anydoor_single(
    anydoor_dir: Path,
    model,
    sampler,
    device: str,
    ref_rgb: np.ndarray,
    ref_mask: np.ndarray,
    tar_rgb: np.ndarray,
    tar_mask: np.ndarray,
    ddim_steps: int = 30,
    guidance_scale: float = 5.0,
    seed: int = 42,
) -> np.ndarray:
    """Chạy suy luận AnyDoor cho 1 cặp (sản phẩm, vùng đặt)."""
    import einops
    import torch
    from datasets.data_utils import get_bbox_from_mask, expand_bbox, pad_to_square, sobel
    from pytorch_lightning import seed_everything

    seed_everything(seed)

    if str(anydoor_dir) not in sys.path:
        sys.path.insert(0, str(anydoor_dir))

    from run_inference import crop_back, process_pairs

    item = process_pairs(ref_rgb, ref_mask, tar_rgb, tar_mask, max_ratio=0.8, enable_shape_control=False)
    ref = item["ref"]
    hint = item["hint"]
    num_samples = 1

    with torch.no_grad():
        control = torch.from_numpy(hint.copy()).float().to(device)
        control = torch.stack([control for _ in range(num_samples)], dim=0)
        control = einops.rearrange(control, "b h w c -> b c h w").clone()

        clip_input = torch.from_numpy(ref.copy()).float().to(device)
        clip_input = torch.stack([clip_input for _ in range(num_samples)], dim=0)
        clip_input = einops.rearrange(clip_input, "b h w c -> b c h w").clone()

        H, W = 512, 512
        cond = {
            "c_concat": [control],
            "c_crossattn": [model.get_learned_conditioning(clip_input)],
        }
        un_cond = {
            "c_concat": [control],
            "c_crossattn": [model.get_learned_conditioning([torch.zeros_like(clip_input)] * num_samples)],
        }
        shape = (4, H // 8, W // 8)
        samples, _ = sampler.sample(
            ddim_steps,
            num_samples,
            shape,
            cond,
            verbose=False,
            eta=0.0,
            unconditional_guidance_scale=guidance_scale,
            unconditional_conditioning=un_cond,
        )
        x_samples = model.decode_first_stage(samples)
        x_samples = (
            (einops.rearrange(x_samples, "b c h w -> b h w c") * 127.5 + 127.5)
            .cpu()
            .numpy()
            .clip(0, 255)
            .astype(np.uint8)
        )

    pred = x_samples[0]
    res = crop_back(
        pred,
        item["tar_image"],
        item["extra_sizes"],
        item["tar_box_yyxx_crop"],
    )
    return res


def insert_furniture_anydoor(
    cleaned_path: Path,
    step1: dict,
    analysis: dict,
    selected_items: list[dict],
    out_dir: Path,
    root_dir: Path,
    anydoor_dir: Path | None = None,
    ddim_steps: int = 30,
    guidance_scale: float = 5.0,
    seed: int = 42,
    progress_callback=None,
) -> dict:
    """Ghép các món nội thất mới vào ảnh cleaned bằng AnyDoor và lưu ảnh kết quả."""
    import torch

    if anydoor_dir is None:
        anydoor_dir = root_dir / "AnyDoor"

    pairs = _match_items_to_slots(step1, analysis, selected_items, root_dir)
    if not pairs:
        return {
            "status": "no_match",
            "message": "Không tìm thấy cặp (sản phẩm gợi ý ↔ vị trí đồ cũ) khớp loại để ghép.",
            "final_path": str(cleaned_path),
            "placed_items": [],
        }

    tar_bgr = cv2.imread(str(cleaned_path), cv2.IMREAD_COLOR)
    if tar_bgr is None:
        raise FileNotFoundError(f"Không đọc được ảnh cleaned: {cleaned_path}")
    tar_rgb = cv2.cvtColor(tar_bgr, cv2.COLOR_BGR2RGB)
    height, width = tar_rgb.shape[:2]

    model, sampler, device = _ensure_anydoor_loaded(anydoor_dir)
    placed_items: list[dict] = []

    try:
        for i, (item, slot, ref_path) in enumerate(pairs):
            if progress_callback:
                progress_callback(i / len(pairs), f"Đang ghép {item.get('Name', ref_path.name)} vào vị trí {slot.get('ten')}...")

            ref_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
            if ref_bgr is None:
                continue
            ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
            ref_mask = _extract_product_mask(ref_rgb)
            tar_mask = _resolve_target_mask(slot, height, width, out_dir)

            tar_rgb = _run_anydoor_single(
                anydoor_dir=anydoor_dir,
                model=model,
                sampler=sampler,
                device=device,
                ref_rgb=ref_rgb,
                ref_mask=ref_mask,
                tar_rgb=tar_rgb,
                tar_mask=tar_mask,
                ddim_steps=ddim_steps,
                guidance_scale=guidance_scale,
                seed=seed + i,
            )
            placed_items.append({
                "name": item.get("Name"),
                "product_id": item.get("Product_id"),
                "category": item.get("Category"),
                "slot": slot.get("ten"),
            })
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = cleaned_path.stem.replace("_cleaned", "")
    final_path = out_dir / f"{stem}_final.png"
    cv2.imwrite(str(final_path), cv2.cvtColor(tar_rgb, cv2.COLOR_RGB2BGR))

    if progress_callback:
        progress_callback(1.0, "Hoàn tất ghép nội thất mới!")

    return {
        "status": "ok",
        "device": device,
        "final_path": str(final_path),
        "placed_items": placed_items,
    }
