"""Giao diện web cho InteriorAI: ảnh -> nhận diện -> prompt -> xóa đồ cũ -> chọn đồ mới -> depth."""

from pathlib import Path
import os
import sys

# Set the CUDA allocator before importing modules that may initialize PyTorch.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import streamlit as st

# Import run_full_pipeline trước để nó thêm các thư mục vào sys.path
from run_full_pipeline import OUTPUT_DIR, ROOT_DIR, run_step1, run_step2
from input_prompt import analyze_prompt
from action.actions import normalize_category
from remove_objects_by_mask import remove_objects_from_entry
from image_furnisher import generate_furnished_image

DEPTH_DIR = ROOT_DIR / "Depth_Estimation"
if str(DEPTH_DIR) not in sys.path:
    sys.path.insert(0, str(DEPTH_DIR))

st.set_page_config(page_title="InteriorAI", layout="wide")
st.title("InteriorAI - Gợi ý nội thất")


def render_pipeline_progress() -> None:
    """Hiển thị thanh tiến trình tổng thể của quy trình xử lý."""
    if "furnished_image" in st.session_state:
        pct, label = 100, "Bước 4/4: Hoàn thành bố trí nội thất mới"
    elif "cleanup" in st.session_state and "result" not in st.session_state:
        pct, label = 100, "Hoàn thành: Đã xóa nội thất cũ (bỏ qua gợi ý sản phẩm)"
    elif "cleanup" in st.session_state and "result" in st.session_state:
        pct, label = 75, "Bước 3/4: Đã xóa đồ cũ & chọn sản phẩm — sẵn sàng bố trí ảnh mới"
    elif "step1" in st.session_state:
        pct, label = 35, "Bước 2/4: Đã nhận diện phòng — nhập yêu cầu để gợi ý hoặc xóa đồ"
    else:
        pct, label = 0, "Bước 1/4: Tải ảnh phòng và phân tích nhận diện"

    st.progress(pct, text=f"Tiến trình: {pct}% — {label}")


render_pipeline_progress()


def find_image(item):
    """Tìm ảnh sản phẩm trong catalog (đổi tên cột nếu catalog của bạn khác)."""
    for key in ("Image_path", "Image", "image_path"):
        value = item.get(key)
        if value and (ROOT_DIR / value).is_file():
            return str(ROOT_DIR / value)
    return None


def raw_targets(step1: dict, categories: list[str]) -> list[str]:
    """Đổi danh mục chuẩn hóa hoặc tên gốc về tên món thật trong ảnh (vd Bed, Table)."""
    if not categories:
        return []
    wanted_raw = {str(cat).strip().lower() for cat in categories if str(cat).strip()}
    wanted_norm = {normalize_category(cat) for cat in categories if str(cat).strip()} - {""}

    matched = []
    for obj in step1.get("danh_sach", []):
        ten = str(obj.get("ten", ""))
        loai = str(obj.get("loai", ""))
        norm_loai = normalize_category(loai)
        if (
            ten.lower() in wanted_raw
            or loai.lower() in wanted_raw
            or (norm_loai and norm_loai in wanted_norm)
        ):
            matched.append(ten)
    return matched


def run_cleanup(image_path: Path, step1: dict, analysis: dict) -> dict:
    """Xóa nội thất cũ theo actions bằng inpaint trên mask của Step 1."""
    actions = analysis["actions"]
    return remove_objects_from_entry(
        image_path=image_path,
        entry=step1,
        out_dir=OUTPUT_DIR,
        mode=analysis["mode"],
        actions={
            "mode": analysis["mode"],
            "remove": raw_targets(step1, actions.get("remove") or []),
            "replace": raw_targets(step1, actions.get("replace") or []),
            "preserve": raw_targets(step1, actions.get("preserve") or []),
        },
        include_replace_in_removal=True,
    )


def run_depth(cleaned_path: Path) -> dict | None:
    """Chạy Depth Estimation cho ảnh cleaned; import trong hàm cho nhẹ lúc khởi động."""
    from main import run_depth_estimation

    metas = run_depth_estimation(
        input_image=cleaned_path,
        output_dir=OUTPUT_DIR / "depth",
    )
    return metas[0] if metas else None


# ---------- Bước 1: tải ảnh và nhận diện ----------
uploaded = st.file_uploader("Tải ảnh phòng", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None and st.button("Phân tích ảnh"):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    progress = st.progress(10, text="Đang lưu ảnh tải lên...")
    image_path = OUTPUT_DIR / f"upload_{uploaded.name}"
    image_path.write_bytes(uploaded.getbuffer())

    progress.progress(35, text="Đang nhận diện phòng và nội thất (Step 1)...")
    st.session_state["step1"] = run_step1(image_path)
    st.session_state["image_path"] = image_path
    for key in ("result", "analysis", "cleanup", "depth", "furnished_image"):  # xóa kết quả cũ
        st.session_state.pop(key, None)
    progress.progress(100, text="Hoàn tất nhận diện ảnh!")
    progress.empty()
    st.rerun()

if "step1" in st.session_state:
    step1 = st.session_state["step1"]
    image_path = st.session_state["image_path"]
    segmented = OUTPUT_DIR / f"{image_path.stem}_segmented.jpg"

    col1, col2 = st.columns(2)
    col1.image(str(image_path), caption="Ảnh gốc", width="stretch")
    col2.image(str(segmented), caption="Kết quả segmentation", width="stretch")

    st.write(f"**Loại phòng:** {step1['phong']} ({step1['do_tin_cay_phong']})")
    st.write("**Nội thất phát hiện:** " + (", ".join(d["ten"] for d in step1["danh_sach"]) or "không có"))

    # ---------- Bước 2: nhập prompt ----------
    st.divider()
    prompt = st.text_input("Nhập yêu cầu thiết kế", placeholder="Ví dụ: Giữ lại sofa, thêm đèn, phong cách tối giản, ngân sách 50 triệu")

    btn_col1, btn_col2 = st.columns(2)
    run_suggest_btn = btn_col1.button("Gợi ý nội thất", type="primary", use_container_width=True)
    skip_suggest_btn = btn_col2.button("Bỏ qua gợi ý, chỉ xóa đồ cũ", use_container_width=True)

    if run_suggest_btn:
        progress = st.progress(15, text="Đang phân tích yêu cầu...")
        analysis = analyze_prompt(prompt=prompt, step1_result=step1)
        st.session_state["analysis"] = analysis

        progress.progress(45, text="Đang tìm và chọn sản phẩm phù hợp...")
        st.session_state["result"] = run_step2(
            prompt=prompt,
            analysis=analysis,
            step1_result=step1,
            image_path=image_path,
        )

        progress.progress(75, text="Đang xóa nội thất cũ...")
        st.session_state["cleanup"] = run_cleanup(image_path, step1, analysis)
        st.session_state.pop("depth", None)
        st.session_state.pop("furnished_image", None)
        progress.progress(100, text="Hoàn tất!")
        progress.empty()
        st.rerun()

    if skip_suggest_btn:
        progress = st.progress(20, text="Đang phân tích đối tượng cần xóa...")
        analysis = analyze_prompt(prompt=prompt, step1_result=step1)
        st.session_state["analysis"] = analysis
        st.session_state.pop("result", None)
        st.session_state.pop("depth", None)
        st.session_state.pop("furnished_image", None)

        progress.progress(60, text="Đang xóa nội thất cũ (bỏ qua gợi ý sản phẩm)...")
        st.session_state["cleanup"] = run_cleanup(image_path, step1, analysis)
        progress.progress(100, text="Hoàn tất xóa nội thất cũ!")
        progress.empty()
        st.rerun()

# ---------- Kết quả ----------
if "analysis" in st.session_state:
    analysis = st.session_state["analysis"]
    result = st.session_state.get("result")
    cleanup = st.session_state.get("cleanup")

    st.subheader("Phân tích prompt")
    c1, c2, c3 = st.columns(3)
    c1.metric("Chế độ", analysis["mode"])
    c2.metric("Phong cách", analysis["style"] or "Không có")
    c3.metric("Ngân sách", f"{analysis['budget']:,}" if analysis["budget"] else "Không có")

    # ---------- Bước 3: xóa nội thất cũ + depth ----------
    if cleanup:
        st.subheader("Ảnh sau khi xóa nội thất cũ")
        c1, c2 = st.columns(2)
        c1.image(cleanup["cleaned_path"], caption="Ảnh cleaned (inpaint)", width="stretch")
        c2.image(cleanup["mask_path"], caption="Mask xóa", width="stretch")

        removed = cleanup.get("removed_items") or []
        st.write("**Đã xóa:** " + (", ".join(removed) if removed else "không có"))
        if cleanup.get("inpaint_method"):
            st.caption(f"Phương pháp xử lý nền: {cleanup['inpaint_method']}")
        if cleanup.get("preserved_items"):
            st.write("**Được giữ lại:** " + ", ".join(cleanup["preserved_items"]))

        if st.button("Ước lượng độ sâu ảnh cleaned"):
            progress = st.progress(25, text="Đang chạy Depth Anything V2...")
            st.session_state["depth"] = run_depth(Path(cleanup["cleaned_path"]))
            progress.progress(100, text="Hoàn tất ước lượng độ sâu!")
            progress.empty()

        depth = st.session_state.get("depth")
        if depth:
            st.image(
                depth["depth_visual_path"],
                caption=f"Depth map ({depth['model']})",
                width="stretch",
            )
            st.caption(
                f"min={depth['depth_min']:.3f} | max={depth['depth_max']:.3f} | "
                f"{depth['processing_time_seconds']}s"
            )
        elif "depth" in st.session_state:
            st.warning("Không chạy được Depth Estimation (xem log terminal).")

    # ---------- Sản phẩm được chọn ----------
    if result:
        st.subheader("Sản phẩm được chọn")
        if not result["selected_items"]:
            st.warning(f"Không chọn được sản phẩm nào (status: {result['status']})")

        for cand in result["selected_items"]:
            item = cand.get("item") or {}
            col_img, col_info = st.columns([1, 3])
            picture = find_image(item)
            if picture:
                col_img.image(picture, width="stretch")
            col_info.write(f"**{item.get('Name')}** ({item.get('Product_id')})")
            col_info.write(f"Loại: {item.get('Category')} | Giá: {cand.get('price_vnd'):,} VND")

    # ---------- Bước 4: dựng ảnh phòng với sản phẩm mới ----------
    if cleanup and result and result["selected_items"]:
        st.subheader("Ảnh phòng sau khi bố trí nội thất mới")
        st.caption("Bản ghép 2D dùng ảnh catalog, ưu tiên vị trí của món cùng loại đã bị xóa.")
        if st.button("Tạo ảnh bố trí nội thất mới", type="primary"):
            try:
                progress = st.progress(20, text="Đang dựng ảnh và bố trí sản phẩm vào phòng...")
                output_path = OUTPUT_DIR / f"{image_path.stem}_furnished.png"
                st.session_state["furnished_image"] = str(generate_furnished_image(
                    cleaned_image=cleanup["cleaned_path"],
                    layout_reference=image_path,
                    selected_items=result["selected_items"],
                    room_objects=step1.get("danh_sach") or [],
                    removed_items=cleanup.get("removed_items") or [],
                    output_path=output_path,
                    project_root=ROOT_DIR,
                ))
                progress.progress(100, text="Hoàn tất tạo ảnh bố trí!")
                progress.empty()
                st.rerun()
            except Exception as exc:
                st.error(f"Không tạo được ảnh: {exc}")

        furnished_path = st.session_state.get("furnished_image")
        if furnished_path and Path(furnished_path).is_file():
            st.image(furnished_path, caption="Ảnh bố trí nội thất mới", width="stretch")
            st.download_button(
                "Tải ảnh bố trí về",
                data=Path(furnished_path).read_bytes(),
                file_name=Path(furnished_path).name,
                mime="image/png",
            )

    if result:
        st.success(f"Tổng giá: {result['total_cost']:,} VND")
        if result["remaining_budget"] is not None:
            st.info(f"Ngân sách còn lại: {result['remaining_budget']:,} VND")
