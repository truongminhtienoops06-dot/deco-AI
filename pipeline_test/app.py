"""Giao diện web cho InteriorAI: ảnh -> nhận diện -> prompt -> gợi ý nội thất."""

import streamlit as st

# Import run_full_pipeline trước để nó thêm các thư mục vào sys.path
from run_full_pipeline import OUTPUT_DIR, ROOT_DIR, run_step1, run_step2
from input_prompt import analyze_prompt

st.set_page_config(page_title="InteriorAI", layout="wide")
st.title("InteriorAI - Gợi ý nội thất")


def find_image(item):
    """Tìm ảnh sản phẩm trong catalog (đổi tên cột nếu catalog của bạn khác)."""
    for key in ("Image_path", "Image", "image_path"):
        value = item.get(key)
        if value and (ROOT_DIR / value).is_file():
            return str(ROOT_DIR / value)
    return None


# ---------- Bước 1: tải ảnh và nhận diện ----------
uploaded = st.file_uploader("Tải ảnh phòng", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None and st.button("Phân tích ảnh"):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image_path = OUTPUT_DIR / f"upload_{uploaded.name}"
    image_path.write_bytes(uploaded.getbuffer())

    with st.spinner("Đang nhận diện..."):
        st.session_state["step1"] = run_step1(image_path)
        st.session_state["image_path"] = image_path
        st.session_state.pop("result", None)  # xóa kết quả cũ

if "step1" in st.session_state:
    step1 = st.session_state["step1"]
    image_path = st.session_state["image_path"]
    segmented = OUTPUT_DIR / f"{image_path.stem}_segmented.jpg"

    col1, col2 = st.columns(2)
    col1.image(str(image_path), caption="Ảnh gốc", use_container_width=True)
    col2.image(str(segmented), caption="Kết quả segmentation", use_container_width=True)

    st.write(f"**Loại phòng:** {step1['phong']} ({step1['do_tin_cay_phong']})")
    st.write("**Nội thất phát hiện:** " + (", ".join(d["ten"] for d in step1["danh_sach"]) or "không có"))

    # ---------- Bước 2: nhập prompt ----------
    st.divider()
    prompt = st.text_input("Nhập yêu cầu thiết kế", placeholder="Ví dụ: Giữ lại sofa, thêm đèn, phong cách tối giản, ngân sách 50 triệu")

    if st.button("Gợi ý nội thất"):
        with st.spinner("Đang chọn đồ..."):
            analysis = analyze_prompt(prompt=prompt, step1_result=step1)
            st.session_state["analysis"] = analysis
            st.session_state["result"] = run_step2(
                prompt=prompt,
                analysis=analysis,
                step1_result=step1,
                image_path=image_path,
            )

# ---------- Kết quả ----------
if "result" in st.session_state:
    analysis = st.session_state["analysis"]
    result = st.session_state["result"]

    st.subheader("Phân tích prompt")
    c1, c2, c3 = st.columns(3)
    c1.metric("Chế độ", analysis["mode"])
    c2.metric("Phong cách", analysis["style"] or "Không có")
    c3.metric("Ngân sách", f"{analysis['budget']:,}" if analysis["budget"] else "Không có")

    st.subheader("Sản phẩm được chọn")
    if not result["selected_items"]:
        st.warning(f"Không chọn được sản phẩm nào (status: {result['status']})")

    for cand in result["selected_items"]:
        item = cand.get("item") or {}
        col_img, col_info = st.columns([1, 3])
        picture = find_image(item)
        if picture:
            col_img.image(picture, use_container_width=True)
        col_info.write(f"**{item.get('Name')}** ({item.get('Product_id')})")
        col_info.write(f"Loại: {item.get('Category')} | Giá: {cand.get('price_vnd'):,} VND")

    st.success(f"Tổng giá: {result['total_cost']:,} VND")
    if result["remaining_budget"] is not None:
        st.info(f"Ngân sách còn lại: {result['remaining_budget']:,} VND")