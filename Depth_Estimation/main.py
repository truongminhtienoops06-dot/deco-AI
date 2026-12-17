from pathlib import Path
import json
import time

import numpy as np
import torch
from PIL import Image
from transformers import pipeline

# 1. Duong dan project
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "dataset" / "test_images"
OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Cau hinh mo hinh
MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"

print("Dang tai Depth Anything V2 Small...")

device = 0 if torch.cuda.is_available() else -1

depth_model = pipeline(
    task="depth-estimation",
    model=MODEL_NAME,
    device=device
)

print("Tai mo hinh thanh cong!")

# 3. Tim anh dau vao
image_extensions = [".jpg", ".jpeg", ".png"]

image_files = [
    f for f in INPUT_DIR.iterdir()
    if f.suffix.lower() in image_extensions
]

image_files.sort()

print(f"Tim thay {len(image_files)} anh.")

if not image_files:
    raise SystemExit("Khong tim thay anh dau vao!")

# 4. Xu ly tung anh
for index, image_path in enumerate(image_files, start=1):
    try:
        print(f"\n[{index}/{len(image_files)}] Dang xu ly: {image_path.name}")

        start_time = time.time()

        image = Image.open(image_path).convert("RGB")
        result = depth_model(image)

        depth_array = (
            result["predicted_depth"]
            .squeeze()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        processing_time = time.time() - start_time

        # 5. Luu ma tran depth
        depth_path = OUTPUT_DIR / f"{image_path.stem}_depth.npy"
        np.save(depth_path, depth_array)

        # 6. Tao anh Depth Map
        depth_min = float(depth_array.min())
        depth_max = float(depth_array.max())

        if depth_max > depth_min:
            depth_normalized = (
                (depth_array - depth_min)
                / (depth_max - depth_min)
                * 255
            ).astype(np.uint8)
        else:
            depth_normalized = np.zeros(
                depth_array.shape, dtype=np.uint8
            )

        visual_path = OUTPUT_DIR / f"{image_path.stem}_depth.png"
        Image.fromarray(depth_normalized).save(visual_path)

        # 7. Luu thong tin JSON
        metadata = {
            "image_id": image_path.stem,
            "input_image": str(image_path.relative_to(BASE_DIR)),
            "model": MODEL_NAME,
            "depth_type": "relative",
            "width": image.width,
            "height": image.height,
            "depth_map_shape": list(depth_array.shape),
            "depth_map_path": str(depth_path.relative_to(BASE_DIR)),
            "depth_visual_path": str(visual_path.relative_to(BASE_DIR)),
            "depth_min": depth_min,
            "depth_max": depth_max,
            "processing_time_seconds": round(processing_time, 3),
            "status": "success"
        }

        json_path = OUTPUT_DIR / f"{image_path.stem}_metadata.json"

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4, ensure_ascii=False)

        print("Da luu:", visual_path.name)
        print("Thoi gian xu ly:", round(processing_time, 3), "giay")

    except Exception as error:
        print(f"LOI khi xu ly {image_path.name}: {error}")

print("\nHOAN THANH DEPTH ESTIMATION!")
