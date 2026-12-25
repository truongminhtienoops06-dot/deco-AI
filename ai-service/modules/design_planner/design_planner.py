"""Compact image-aware interior design planner."""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_CATEGORIES = ("sofa", "coffee_table", "chair", "lamp", "storage", "decor")
MAX_IMAGE_EDGE = 768


def _strings(values: Iterable[Any] | None) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = str(value or "").strip()
        if text and text.casefold() not in seen:
            result.append(text)
            seen.add(text.casefold())
    return result


def _read_image(path: str | Path) -> Image.Image:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned image not found: {path}")
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
        return image.copy()


@lru_cache(maxsize=1)
def _load_model(model_id: str, requested_device: str):
    """Load Qwen2.5-VL in 4-bit on CUDA to fit a 4 GB GPU."""
    import torch
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2_5_VLForConditionalGeneration,
    )

    if requested_device == "cpu" or not torch.cuda.is_available():
        raise RuntimeError(
            "Qwen2.5-VL-3B planner requires a CUDA GPU for this 4-bit setup. "
            "Use the smaller model explicitly on CPU or provide a CUDA GPU."
        )

    min_pixels = 196 * 28 * 28
    max_pixels = 448 * 28 * 28
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=min_pixels, max_pixels=max_pixels
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quantization,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    model.eval()
    device = next(model.parameters()).device
    return processor, model, device


def _make_instruction(
    prompt: str, room_type: str, style: str, detected: list[str],
    preserved: list[str], excluded: list[str], requested: list[str],
    categories: list[str],
) -> str:
    category_types = {
        "sofa": "sofas and armchairs",
        "coffee_table": "coffee tables and side tables",
        "chair": "chairs and stools",
        "lamp": "lighting fixtures and lamps",
        "storage": "cabinets, shelves, and storage furniture",
        "decor": "plants, art, and decorative objects",
    }
    category_guide = {
        category: category_types.get(category, category.replace("_", " "))
        for category in categories
    }
    return f"""Act as an interior stylist. Read the whole room photo: identify the room,
existing style, palette, materials, furniture, lighting, and visual balance. Then create
a cohesive styling plan that makes the room feel warmer, more lively, polished, and
beautiful. Think about the overall visual composition as a coordinated set, not one
functional item in isolation. Consider complementary lighting, plants or decor, accent
seating, and other supported categories when they improve this particular room. A room
can need styling even when its essential furniture is present. Do not force items that
do not fit, but do not return an empty list just because the essentials are present.
There is no fixed number of suggestions: include the complementary additions that
meaningfully improve the room, and stop before the room would feel cluttered.

Do not copy wording from this instruction. Use only allowed catalog categories.
The user may write in Vietnamese. Interpret Vietnamese intent accurately: "sinh động"
means tasteful visual interest, "đẹp" means a coherent attractive look, and "ấm cúng"
means warmth and comfort. Preserve all explicit keep, remove, and style constraints.
Do not repeat objects clearly visible or objects the user wants preserved. Respect
explicit user requests and exclusions. Never convert a remove/delete request into an
addition. Items or categories explicitly marked for removal must not appear in
missing_items, even if they are absent from the cleaned photo. Only explicit add or
replace requests count as user-requested additions. Keep each suggestion appropriate for the
identified room; do not invent a separate living area or add living-room furniture to
a bedroom without a visible lounge area. Category and item_name must describe the same
product; use an exact allowed category, never a generic label such as furniture. If no
prompt was given, infer a suitable style and make the room look intentionally designed.
Placement is a relative verbal suggestion, never a pixel coordinate.

Room type from earlier analysis: {room_type or "unknown"}
Style extracted from prompt: {style or "unknown"}
User request: {prompt.strip() or "No prompt; infer from the photo."}
Originally detected objects: {json.dumps(detected, ensure_ascii=False)}
Objects to preserve: {json.dumps(preserved, ensure_ascii=False)}
Categories forbidden by user: {json.dumps(excluded, ensure_ascii=False)}
Categories explicitly requested: {json.dumps(requested, ensure_ascii=False)}
Allowed categories and the product types they mean:
{json.dumps(category_guide, ensure_ascii=False)}

Return one JSON object only. It must have keys room_type, style, and missing_items.
Use a real value from the photo for room_type and style, or null if uncertain.
Each missing_items entry must have item_name, category, description, placement, and
reason. Category must exactly match one allowed category. Use an empty list when
nothing should be added. All values must describe this photo, not this instruction."""


def _generate(
    processor, model, actual_device, rendered: str,
    images: list[Any] | None = None, max_new_tokens: int = 320,
) -> str:
    """Chạy 1 lượt generate cho Qwen2.5-VL và trả text đã decode."""
    import torch

    kwargs = {"images": images} if images is not None else {}
    inputs = processor(text=rendered, return_tensors="pt", **kwargs)
    model_dtype = next(model.parameters()).dtype
    inputs = {
        key: (
            value.to(device=actual_device, dtype=model_dtype)
            if hasattr(value, "is_floating_point") and value.is_floating_point()
            else value.to(actual_device) if hasattr(value, "to") else value
        )
        for key, value in inputs.items()
    }
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


def generate_json(
    instruction: str,
    max_new_tokens: int = 256,
    device: str = "auto",
    model_id: str | None = None,
) -> dict[str, Any]:
    """Gọi Qwen2.5-VL (chỉ chữ) và parse JSON trả về; dùng chung model với planner."""
    selected_model = model_id or os.getenv("DESIGN_PLANNER_MODEL", DEFAULT_MODEL_ID)
    processor, model, actual_device = _load_model(selected_model, device.lower())
    messages = [{"role": "user", "content": instruction}]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    response = _generate(processor, model, actual_device, rendered, max_new_tokens=max_new_tokens)
    if os.getenv("DESIGN_PLANNER_DEBUG") == "1":
        print("PLANNER_RAW_RESPONSE:", response)
    return _parse_json(response)


def _parse_json(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char == "{":
            try:
                data, _ = decoder.raw_decode(text[index:])
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue

    # Small VLMs sometimes emit a compact YAML-like answer instead of JSON.
    room_match = re.search(r"(?im)^\s*room_type\s*:\s*(.+?)\s*$", text)
    style_match = re.search(r"(?im)^\s*style\s*:\s*(.+?)\s*$", text)
    items_match = re.search(r"(?im)missing_items\s*:\s*\[([^\]]*)\]", text)
    if items_match:
        items = []
        for value in items_match.group(1).split(","):
            category = value.strip().strip("\"' ")
            if category:
                items.append({"item_name": category.replace("_", " "), "category": category})
        return {
            "room_type": room_match.group(1).strip() if room_match else None,
            "style": style_match.group(1).strip() if style_match else None,
            "missing_items": items,
        }
    raise ValueError(f"Planner did not return a JSON object: {text[:400]}")


def _infer_category(item_name: str, allowed: dict[str, str]) -> str | None:
    text = " ".join(item_name.casefold().replace("-", " ").replace("_", " ").split())
    aliases = {
        "sofa": ("sofa", "couch", "armchair"),
        "coffee_table": ("coffee table", "side table", "table"),
        "chair": ("chair", "stool", "ottoman"),
        "lamp": ("lamp", "lighting", "light"),
        "storage": ("storage", "cabinet", "shelf", "wardrobe", "bookcase"),
        "decor": ("decor", "plant", "vase", "artwork", "decoration"),
    }
    for category, terms in aliases.items():
        if category in allowed and any(term in text for term in terms):
            return allowed[category]
    return allowed.get(text)


def _normalize(
    raw: dict[str, Any], prompt: str, room_type: str, style: str,
    categories: list[str], requested: list[str], excluded: list[str],
    preserved: list[str], model_id: str,
) -> dict[str, Any]:
    allowed = {value.casefold(): value for value in categories}
    requested_keys = {value.casefold() for value in requested}
    preserved_keys = {
        category.casefold()
        for value in preserved
        if (category := _infer_category(value, allowed)) is not None
    }
    blocked = {value.casefold() for value in excluded} | preserved_keys
    candidates = raw.get("missing_items")
    candidates = list(candidates) if isinstance(candidates, list) else []
    for category in requested:
        candidates.append({
            "item_name": category.replace("_", " "),
            "category": category,
            "description": prompt.strip() or style or "match existing room",
            "placement": "choose a suitable free location",
            "reason": "explicitly requested by user",
        })

    missing: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in candidates:
        if not isinstance(item, dict):
            continue
        item_name = str(item.get("item_name") or "").strip()
        raw_key = str(item.get("category") or "").strip().casefold()
        category = allowed.get(raw_key) or _infer_category(item_name, allowed)
        key = category.casefold() if category else raw_key
        if not category or key in blocked or key in seen:
            continue
        seen.add(key)
        missing.append({
            "item_name": item_name or category.replace("_", " "),
            "category": category,
            "description": str(item.get("description") or prompt or style or "").strip(),
            "placement": str(item.get("placement") or "choose a suitable free location").strip(),
            "reason": str(item.get("reason") or "").strip(),
        })

    inferred_style = str(raw.get("style") or "").strip()
    selected_style = style.strip() or (
        inferred_style
        if inferred_style.casefold() not in {"null", "unknown", "style name or null"}
        else ""
    )
    inferred_room = str(raw.get("room_type") or "").strip()
    if inferred_room.casefold() in {"unknown", "short type", "null"}:
        inferred_room = ""
    return {
        "schema_version": 1,
        "status": "ready" if missing else "no_missing_items",
        "room_type": inferred_room or room_type.strip(),
        "style": selected_style or None,
        "prompt": prompt,
        "planner_model": model_id,
        "missing_items": missing,
        "add_categories": [item["category"] for item in missing],
    }


def plan_missing_items(
    image_path: str | Path,
    prompt: str = "",
    room_type: str = "",
    style: str = "",
    detected_items: Iterable[str] | None = None,
    preserved_items: Iterable[str] | None = None,
    excluded_categories: Iterable[str] | None = None,
    requested_categories: Iterable[str] | None = None,
    available_categories: Iterable[str] | None = None,
    device: str = "auto",
    model_id: str | None = None,
) -> dict[str, Any]:
    """Plan from a cleaned image and return JSON-ready missing_items.

    Pass catalog categories to keep output compatible with downstream retrieval.
    Empty prompt lets the model infer room style and useful gaps from the image.
    """
    categories = _strings(available_categories) or list(DEFAULT_CATEGORIES)
    requested = _strings(requested_categories)
    excluded = _strings(excluded_categories)
    preserved = _strings(preserved_items)
    selected_model = model_id or os.getenv("DESIGN_PLANNER_MODEL", DEFAULT_MODEL_ID)
    image = _read_image(image_path)
    processor, model, actual_device = _load_model(selected_model, device.lower())
    instruction = _make_instruction(
        prompt, room_type, style, _strings(detected_items),
        preserved, excluded, requested, categories,
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": instruction},
        ],
    }]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    import torch
    try:
        response = _generate(
            processor, model, actual_device, rendered,
            images=[image], max_new_tokens=320,
        )
    except torch.cuda.OutOfMemoryError:
        if actual_device != "cuda":
            raise
        del model
        _load_model.cache_clear()
        torch.cuda.empty_cache()
        processor, model, actual_device = _load_model(selected_model, "cpu")
        response = _generate(
            processor, model, actual_device, rendered,
            images=[image], max_new_tokens=320,
        )
    if os.getenv("DESIGN_PLANNER_DEBUG") == "1":
        print("PLANNER_RAW_RESPONSE:", response)
    return _normalize(
        _parse_json(response), prompt, room_type, style, categories,
        requested, excluded, preserved, selected_model,
    )


def save_plan_json(plan: dict[str, Any], output_path: str | Path) -> Path:
    """Persist a plan as UTF-8 JSON for the next pipeline stage."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
