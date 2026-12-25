# InteriorAI

Hệ thống AI hỗ trợ thiết kế nội thất và gợi ý đồ nội thất tự động từ ảnh căn phòng và yêu cầu người dùng (prompt).

## 1. Cấu trúc thư mục

- `room and furniture segmentation(step 1)/`: Mã nguồn Step 1, prompt, actions và model weights.
- `ai-service/modules/`: Các module thiết kế và truy xuất nội thất.
- `pipeline_test/`: Giao diện Streamlit và pipeline tích hợp.
- `Depth_Estimation/`, `Mask_Generation/`: Mã nguồn và dữ liệu đánh giá tương ứng.
- `raw_pictures/`, `furniture_data.csv`: Ảnh và danh mục nội thất.
- `run_step2_pipeline.py`: Pipeline chọn nội thất Step 2.

## 2. Cài đặt môi trường

```bash
git clone https://github.com/<org-or-user>/InteriorAI.git
cd InteriorAI

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

## 3. Tải dữ liệu & Model Weights (Google Drive)

Trọng số mô hình (`room.pt`, `furniture.pt`) và bộ ảnh sản phẩm hiện được lưu trong repository theo cấu trúc cũ. Xem vị trí tệp tại:
- [`models/README.md`](models/README.md)
- [`data/README.md`](data/README.md)

## 4. Chạy thực nghiệm & Demo

**Khởi chạy Demo Streamlit:**
```bash
streamlit run pipeline_test/app.py
```
Phần ghép ảnh nội thất là module nội bộ `pipeline_test/image_furnisher.py`; không cần cài package `image_furnisher` riêng.

**Chạy Pipeline end-to-end (CLI):**
```bash
python pipeline_test/run_full_pipeline.py
```

**Chạy Step 2 (Lọc & gợi ý nội thất):**
```bash
python run_step2_pipeline.py
```

## 5. Trích dẫn

```bibtex
@software{interiorai2026,
  title  = {InteriorAI: AI-Powered Interior Design and Furniture Recommendation System},
  author = {<Ten_Thanh_Vien_1> and <Ten_Thanh_Vien_2> and <Ten_Thanh_Vien_3> and <Ten_Thanh_Vien_4> and <Ten_Thanh_Vien_5>},
  year   = {2026},
  url    = {https://github.com/<org-or-user>/InteriorAI}
}
```
