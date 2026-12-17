import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional

from action.actions import (
    CATEGORY_ALIAS_MAP,
    build_actions,
    extract_detected_categories,
    normalize_detected_categories,
)

# Từ khóa nhận diện style (khớp furniture_data.csv)
STYLE_KEYWORDS: Dict[str, List[str]] = {
    "Minimalist": ["minimalist", "tối giản", "toi gian", "đơn giản"],
    "Modern": ["modern", "hiện đại", "hien dai"],
    "Scandinavian": ["scandinavian", "bắc âu", "bac au", "nordic"],
    "Classic Luxury": ["classic luxury", "luxury", "cổ điển", "tân cổ điển", "sang trọng", "cao cấp"],
    "Noel": ["noel", "giáng sinh", "giang sinh", "christmas"],
}

# Từ khóa nhận diện loại phòng (khớp nhãn room.pt)
ROOM_KEYWORDS: Dict[str, List[str]] = {
    "phong_khach": ["phòng khách", "phong khach", "living room"],
    "phong_ngu": ["phòng ngủ", "phong ngu", "bedroom"],
    "bep": ["phòng bếp", "nhà bếp", "bếp", "kitchen"],
    "phong_an": ["phòng ăn", "phong an", "dining room"],
    "phong_tam": ["phòng tắm", "nhà tắm", "nhà vệ sinh", "bathroom"],
}

# Từ khóa nhận diện hành động trong chế độ partial_edit
ACTION_KEYWORDS: Dict[str, List[str]] = {
    "remove": [
        "xóa bỏ", "xoá bỏ", "loại bỏ", "dọn bỏ", "gỡ bỏ",
        "xóa", "xoá", "bỏ bớt", "bỏ đi", "bỏ", "vứt", "gỡ",
        "remove", "delete",
    ],
    "replace": [
        "thay thế", "thay bằng", "đổi sang", "đổi thành", "nâng cấp",
        "thay", "đổi", "replace", "swap", "change",
    ],
    "preserve": [
        "giữ nguyên", "giữ lại", "không đổi", "không thay", "bảo toàn",
        "giữ", "keep", "preserve", "retain",
    ],
    "add": [
        "bổ sung", "đặt thêm", "mua thêm", "lắp thêm", "cho thêm", "trang bị thêm",
        "thêm", "add", "insert",
    ],
}

# Sắp xếp alias từ dài đến ngắn để match cụm từ cụ thể trước (vd: "ghế sofa" trước "ghế")
_SORTED_ALIASES = sorted(CATEGORY_ALIAS_MAP.keys(), key=len, reverse=True)
_ALIAS_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(k) for k in _SORTED_ALIASES) + r")(?!\w)",
    flags=re.IGNORECASE,
)


def extract_budget(prompt: Optional[str]) -> Optional[int]:
    """Trích xuất ngân sách (VNĐ) từ prompt."""
    if not prompt or not prompt.strip():
        return None

    text = prompt.lower().strip()

    m_trieu = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:triệu|tr)\b", text)
    if m_trieu:
        num = float(m_trieu.group(1).replace(",", "."))
        return int(round(num * 1_000_000))

    m_k = re.search(r"(\d+(?:[.,]\d+)?)\s*k\b", text)
    if m_k:
        num = float(m_k.group(1).replace(",", "."))
        return int(round(num * 1_000))

    m_vnd = re.search(r"\b(\d{1,3}(?:[.,]\d{3})+|\d{6,})\s*(?:vnđ|vnd|đ)?\b", text)
    if m_vnd:
        raw_digits = re.sub(r"[.,]", "", m_vnd.group(1))
        if raw_digits.isdigit():
            val = int(raw_digits)
            if val >= 100_000:
                return val

    return None


def extract_style(prompt: Optional[str]) -> Optional[str]:
    """Trích xuất phong cách thiết kế từ prompt."""
    if not prompt:
        return None
    text = prompt.lower()
    for style_name, keywords in STYLE_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return style_name
    return None


def extract_room_type(prompt: Optional[str]) -> Optional[str]:
    """Trích xuất loại phòng từ prompt nếu có nhắc đến."""
    if not prompt:
        return None
    text = prompt.lower()
    for room_code, keywords in ROOM_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return room_code
    return None


def _extract_categories_in_clause(clause: str) -> List[str]:
    """Tìm các danh mục nội thất xuất hiện trong một mệnh đề của prompt."""
    found: List[str] = []
    for match in _ALIAS_PATTERN.finditer(clause):
        raw_term = match.group(1).lower()
        mapped = CATEGORY_ALIAS_MAP.get(raw_term)
        if mapped and mapped not in found:
            found.append(mapped)
    return found


def _detect_clause_action(clause: str) -> Optional[str]:
    """Xác định hành động chính của mệnh đề (remove / replace / preserve / add)."""
    text = clause.lower()
    best_action: Optional[str] = None
    best_pos = len(text) + 1

    for action_name, keywords in ACTION_KEYWORDS.items():
        for kw in keywords:
            m = re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text)
            if m and m.start() < best_pos:
                best_pos = m.start()
                best_action = action_name

    return best_action


def parse_prompt_actions(prompt: Optional[str]) -> Dict[str, List[str]]:
    """
    Bóc tách các món đồ theo từng hành động add / replace / preserve / remove từ prompt.
    """
    parsed: Dict[str, List[str]] = {
        "add": [],
        "replace": [],
        "preserve": [],
        "remove": [],
    }
    if not prompt or not prompt.strip():
        return parsed

    # Tách câu thành các mệnh đề nhỏ theo dấu câu hoặc từ nối
    clauses = re.split(r"[,;.\n]+|\b(?:và|rồi|đồng thời|nhưng|còn)\b", prompt, flags=re.IGNORECASE)

    last_action: Optional[str] = None
    for raw_clause in clauses:
        clause = raw_clause.strip()
        if not clause:
            continue

        action = _detect_clause_action(clause) or last_action
        if not action:
            continue

        cats = _extract_categories_in_clause(clause)
        if cats:
            for cat in cats:
                if cat not in parsed[action]:
                    parsed[action].append(cat)
            last_action = action
        elif _detect_clause_action(clause):
            last_action = action

    return parsed


def classify_mode(prompt: Optional[str], parsed_actions: Optional[Dict[str, List[str]]] = None) -> str:
    """
    Tự phân loại chế độ chỉnh sửa:
      - 'partial_edit': prompt chỉ định cụ thể món cần thêm, đổi, giữ hoặc xóa.
      - 'full_redesign': prompt chung chung (chỉ nêu style/budget hoặc thiết kế lại toàn bộ).
    """
    if not prompt or not prompt.strip():
        return "full_redesign"

    actions = parsed_actions if parsed_actions is not None else parse_prompt_actions(prompt)
    has_specific_items = any(actions.get(k) for k in ("add", "replace", "preserve", "remove"))
    return "partial_edit" if has_specific_items else "full_redesign"


def analyze_prompt(
    prompt: str,
    step1_result: Optional[Dict[str, Any]] = None,
    detected_categories: Optional[Iterable[str]] = None,
    room_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Phân tích prompt + kết quả Step 1 để trả về:
      - detected_categories (đã chuẩn hóa)
      - mode ('full_redesign' hoặc 'partial_edit')
      - actions ({'add', 'replace', 'preserve', 'remove'})
      - style, budget, room_type
    """
    if detected_categories is not None:
        normalized_detected = normalize_detected_categories(detected_categories)
    elif step1_result is not None:
        normalized_detected = extract_detected_categories(step1_result)
    else:
        normalized_detected = []

    effective_room = (
        room_type
        or (step1_result.get("phong") if isinstance(step1_result, dict) else None)
        or extract_room_type(prompt)
    )

    parsed_actions = parse_prompt_actions(prompt)
    mode = classify_mode(prompt, parsed_actions)
    actions = build_actions(
        mode=mode,
        room_type=effective_room,
        detected_categories=normalized_detected,
        parsed_actions=parsed_actions,
    )

    return {
        "prompt": prompt,
        "room_type": effective_room,
        "style": extract_style(prompt),
        "budget": extract_budget(prompt),
        "mode": mode,
        "detected_categories": normalized_detected,
        "actions": actions,
    }


if __name__ == "__main__":
    # Thử nghiệm với kết quả Step 1 (nếu có ket_qua.json) và 2 dạng prompt
    ket_qua_path = Path(__file__).resolve().parent / "ket_qua_test" / "ket_qua.json"
    sample_step1: Dict[str, Any]
    if ket_qua_path.is_file():
        data = json.loads(ket_qua_path.read_text(encoding="utf-8"))
        sample_step1 = data[1] if len(data) > 1 else data[0]
    else:
        sample_step1 = {
            "anh": "demo.jpg",
            "phong": "phong_khach",
            "chi_tiet": {"Sofa": 2, "Table": 1, "Lamp": 1, "Plant": 2, "Chair#Stool": 1},
        }

    prompts = input("Nhập các prompt (phân tách bằng dấu phẩy): ").split(",")

    for p in prompts:
        output = analyze_prompt(prompt=p, step1_result=sample_step1)
        print("=" * 60)
        print(json.dumps(output, ensure_ascii=False, indent=2))
