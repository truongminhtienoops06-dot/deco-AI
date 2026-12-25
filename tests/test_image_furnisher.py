import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "room and furniture segmentation(step 1)"))
sys.path.insert(0, str(ROOT_DIR / "pipeline_test"))

from image_furnisher import generate_furnished_image


class GenerateFurnishedImageTests(unittest.TestCase):
    def test_places_matching_product_into_removed_object_bbox(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            product_path = root / "product.png"
            cleaned_path = root / "cleaned.png"
            reference_path = root / "room.png"
            output_path = root / "output" / "furnished.png"

            product = np.full((10, 10, 3), 255, dtype=np.uint8)
            product[2:8, 3:7] = [255, 0, 0]
            Image.fromarray(product).save(product_path)
            Image.new("RGB", (100, 80), "black").save(cleaned_path)
            Image.new("RGB", (100, 80), "black").save(reference_path)

            result = generate_furnished_image(
                cleaned_image=cleaned_path,
                layout_reference=reference_path,
                selected_items=[{
                    "item": {
                        "Product_id": "P1",
                        "Category": "sofa",
                        "image_path": str(product_path),
                    }
                }],
                room_objects=[{
                    "ten": "Sofa 1",
                    "loai": "sofa",
                    "bbox": [20, 15, 60, 55],
                }],
                removed_items=["Sofa 1"],
                output_path=output_path,
                project_root=root,
            )

            self.assertEqual(result, output_path)
            self.assertTrue(output_path.is_file())
            pixels = np.asarray(Image.open(output_path).convert("RGB"))
            self.assertTrue(np.all(pixels[20, 30] == [255, 0, 0]))
            self.assertTrue(np.all(pixels[5, 5] == 0))


if __name__ == "__main__":
    unittest.main()
