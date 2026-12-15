from pathlib import Path
import pandas as pd

df = pd.read_csv("furniture_processed.csv")

# 1. Xóa khoảng trắng thừa ở các cột chữ
for col in ["Product_id", "Name", "Category", "image_path", "product_url", "style"]:
  if col in df.columns:
    df[col] = df[col].astype(str).str.strip()

# 2. Chuẩn hóa Price_vnd sang số nguyên (VNĐ)
df["Price_vnd"] = (
    df["Price_vnd"]
    .str.replace(".", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)
df["Price_vnd"] = pd.to_numeric(df["Price_vnd"], errors="raise").astype(int)

# 3. Đổi đường dẫn tuyệt đối của máy cá nhân sang đường dẫn tương đối (nếu nằm trong thư mục dự án)
base_dir = Path("/Users/anbinh6/Documents/interior_data")


def to_relative_path(p: str) -> str:
  path_obj = Path(p)
  try:
    return path_obj.relative_to(base_dir).as_posix()
  except ValueError:
    return path_obj.as_posix()


df["image_path"] = df["image_path"].apply(to_relative_path)

df.to_csv("furniture_clean.csv", index=False)
print("Đã lưu furniture_clean.csv thành công!")