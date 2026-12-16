from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional

ROOT_DIR = Path(__file__).resolve().parent
AI_SERVICE_DIR = ROOT_DIR / "ai-service"
if AI_SERVICE_DIR.exists() and str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

from hard_filter import (
    hard_filter_furniture,
    load_furniture,
    resolve_target_categories,
)
from modules.furniture_retrieval import FurnitureRetrieval
from modules.furniture_retrieval.budget_parser import extract_budget_from_prompt
from modules.furniture_retrieval.budget_selector import select_within_budget


def run_step2_selection(
    prompt: str,
    style: Optional[str] = None,
    budget: Optional[int] = None,
    room_type: str = "",
    colors: Optional[List[str]] = None,
    materials: Optional[List[str]] = None,
    target_categories: Optional[Iterable[str]] = None,
    actions: Optional[Dict[str, Iterable[str]]] = None,
    detected_categories: Optional[Iterable[str]] = None,
    excluded_ids: Optional[Iterable[str]] = None,
    catalog_path: str = "furniture_data.csv",
    catalog_base_dir: Optional[Path] = None,
    top_k_per_category: int = 5,
    max_items: Optional[int] = None,
    one_per_category: bool = True,
    unlimited_categories: Iterable[str] = ("decor",),
    retriever: Optional[FurnitureRetrieval] = None,
) -> Dict[str, Any]:
    effective_budget = budget if budget is not None else extract_budget_from_prompt(prompt)

    effective_actions: Optional[Dict[str, Iterable[str]]] = actions
    if effective_actions is None and target_categories is not None:
        effective_actions = {"add": [str(c).strip() for c in target_categories if str(c).strip()]}

    df = load_furniture(catalog_path)
    filtered_df = hard_filter_furniture(
        df=df,
        budget=effective_budget,
        actions=effective_actions,
        detected_categories=detected_categories,
        excluded_ids=excluded_ids,
    )

    resolved_cats = resolve_target_categories(
        actions=effective_actions,
        detected_categories=detected_categories,
    )
    fallback_cats = resolved_cats if resolved_cats else ["sofa", "table", "chair", "decor"]
    missing_items = [{"category": str(cat).strip()} for cat in fallback_cats if str(cat).strip()]

    base_dir = catalog_base_dir if catalog_base_dir is not None else ROOT_DIR
    matcher_engine = retriever or FurnitureRetrieval(catalog_base_dir=base_dir)

    design_context: Dict[str, Any] = {
        "style": style or "",
        "colors": list(colors or []),
        "materials": list(materials or []),
        "prompt_notes": prompt,
    }

    ranked_candidates = matcher_engine.retrieve_as_list(
        missing_items=missing_items,
        catalog=filtered_df,
        room_type=room_type,
        design_context=design_context,
        top_k=top_k_per_category,
    )

    selection = select_within_budget(
        ranked_candidates=ranked_candidates,
        budget=effective_budget,
        max_items=max_items,
        one_per_category=one_per_category,
        unlimited_categories=unlimited_categories,
    )

    return {
        "budget": effective_budget,
        "filtered_count": len(filtered_df),
        "ranked_candidates": ranked_candidates,
        **selection,
    }


if __name__ == "__main__":
    sample_prompt = "Thiết kế phòng khách phong cách tối giản, ngân sách là 1 triệu"
    sample_style = "Minimalist"

    output = run_step2_selection(
        prompt=sample_prompt,
        style=sample_style,
        room_type="living_room",
        target_categories=["sofa", "table", "chair", "decor"],
        top_k_per_category=5,
        one_per_category=True,
        unlimited_categories=("decor",),
    )

    remaining = output["remaining_budget"]
    remaining_str = "Không giới hạn" if remaining is None else f"{remaining:,} VNĐ"

    print(
        f"Ngân sách áp dụng: {output['budget']:,} VNĐ"
        if output["budget"] is not None
        else "Ngân sách áp dụng: Không giới hạn"
    )
    print(f"Số món qua lọc cứng: {output['filtered_count']}")
    print(f"Số ứng viên sau SigLIP: {len(output['ranked_candidates'])}")
    print(f"Số món được chọn: {len(output['selected'])}")
    print(f"Tổng chi phí: {output['total_cost']:,} VNĐ | Còn lại: {remaining_str}")

    for idx, entry in enumerate(output["selected"], start=1):
        item = entry.get("item") or {}
        name = item.get("Name") or item.get("name") or item.get("product_name") or "N/A"
        cat = entry.get("category") or item.get("Category") or item.get("category") or "N/A"
        price = entry.get("price_vnd", 0)
        score = entry.get("final_score", 0.0)
        print(f"  {idx}. [{cat}] {name} | {price:,} VNĐ | score={score:.4f}")