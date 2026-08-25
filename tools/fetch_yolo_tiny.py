# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Fetches the Tiny-YOLOv2 ONNX model on demand into target/opencv_parity/.
# The model is NOT committed to this repository (no git-lfs here); run this
# script once before running the OpenCV parity demo pair:
#
#   python tools/fetch_yolo_tiny.py
#   cargo run -p tpt-cv-cli --example opencv_parity_demo -- \
#       target/opencv_parity/tiny-yolov2.onnx samples/input.jpg
#   python tools/opencv_parity_demo.py target/opencv_parity/tiny-yolov2.onnx \
#       samples/input.jpg

import sys
import urllib.request
from pathlib import Path

DEFAULT_URL = (
    "https://github.com/onnx/models/raw/main/"
    "validated/vision/object_detection_segmentation/"
    "tiny-yolov2/model/tiny-yolov2-8.onnx"
)


def main() -> int:
    out_dir = Path("target") / "opencv_parity"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tiny-yolov2.onnx"

    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    if out_path.exists():
        print(f"already present: {out_path}")
        return 0

    print(f"downloading {url}")
    urllib.request.urlretrieve(url, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path} ({size_mb:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
