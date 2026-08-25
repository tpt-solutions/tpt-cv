# SPDX-License-Identifier: MIT OR Apache-2.0
#
# OpenCV parity demo (OpenCV side): runs the same Tiny-YOLOv2 ONNX model
# through cv2.dnn, decodes detections identically to the Rust example, then
# composites a side-by-side PNG and prints a numeric IoU diff summary.
#
# Requires: pip install opencv-python numpy
#
# Usage:
#   cargo run -p tpt-cv-cli --example opencv_parity_demo -- \
#       target/opencv_parity/tiny-yolov2.onnx samples/input.jpg
#   python tools/opencv_parity_demo.py target/opencv_parity/tiny-yolov2.onnx \
#       samples/input.jpg

import sys
from pathlib import Path

import cv2
import numpy as np

NET_INPUT = 416
GRID = 13
ANCHORS = [(1.08, 1.19), (3.42, 4.41), (6.63, 11.38), (9.42, 5.11), (16.62, 10.52)]
SCORE_THRESHOLD = 0.30
NMS_IOU = 0.45

OUT_DIR = Path("target") / "opencv_parity"


def decode_output(raw: np.ndarray) -> list:
    """raw: [125, 13, 13] float output; returns normalized center-format boxes."""
    boxes = []
    for cy in range(GRID):
        for cx in range(GRID):
            for b, (aw, ah) in enumerate(ANCHORS):
                base = b * 25
                tx, ty = raw[base, cy, cx], raw[base + 1, cy, cx]
                tw, th = raw[base + 2, cy, cx], raw[base + 3, cy, cx]
                obj = 1.0 / (1.0 + np.exp(-raw[base + 4, cy, cx]))
                score = obj * float(raw[base + 5: base + 25, cy, cx].max())
                if score < SCORE_THRESHOLD:
                    continue
                boxes.append(
                    [
                        (cx + 1.0 / (1.0 + np.exp(-tx))) / GRID,
                        (cy + 1.0 / (1.0 + np.exp(-ty))) / GRID,
                        aw * float(np.exp(tw)) / NET_INPUT,
                        ah * float(np.exp(th)) / NET_INPUT,
                        float(score),
                    ]
                )
    return boxes


def nms(boxes: list) -> list:
    boxes = sorted(boxes, key=lambda x: -x[4])

    def iou(a, b):
        ax0, ay0 = a[0] - a[2] / 2, a[1] - a[3] / 2
        bx0, by0 = b[0] - b[2] / 2, b[1] - b[3] / 2
        inter = max(0.0, min(ax0 + a[2], bx0 + b[2]) - max(ax0, bx0)) * max(
            0.0, min(ay0 + a[3], by0 + b[3]) - max(ay0, by0)
        )
        union = a[2] * a[3] + b[2] * b[3] - inter
        return inter / union if union > 0 else 0.0

    kept = []
    for box in boxes:
        if all(iou(k, box) < NMS_IOU for k in kept):
            kept.append(box)
    return kept


def draw(img: np.ndarray, boxes: list, color) -> None:
    h, w = img.shape[:2]
    for cx, cy, bw, bh, _ in boxes:
        p0 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
        p1 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
        cv2.rectangle(img, p0, p1, color, 2)


def main() -> int:
    model_path, image_path = sys.argv[1], sys.argv[2]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    net = cv2.dnn.readNetFromONNX(model_path)
    img = cv2.imread(image_path)
    if img is None:
        print(f"cannot read image {image_path}", file=sys.stderr)
        return 1
    blob = cv2.dnn.blobFromImage(
        img, 1.0 / 255.0, (NET_INPUT, NET_INPUT), swapRB=True, crop=False
    )
    net.setInput(blob)
    out = net.forward()[0]
    print(f"cv2.dnn output shape {out.shape}")

    ours = nms(decode_output(out))
    print(f"{len(ours)} cv2.dnn detections after NMS")
    draw(img, ours, (0, 255, 0))

    # Load the tpt-cv detections produced by the Rust example.
    tptcv_file = OUT_DIR / "tptcv_detections.txt"
    theirs = []
    if tptcv_file.exists():
        for line in tptcv_file.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                theirs.append([float(p) for p in parts])
    else:
        print(
            f"warning: {tptcv_file} missing — run the Rust example first",
            file=sys.stderr,
        )

    def iou(a, b):
        ax0, ay0 = a[0] - a[2] / 2, a[1] - a[3] / 2
        bx0, by0 = b[0] - b[2] / 2, b[1] - b[3] / 2
        inter = max(0.0, min(ax0 + a[2], bx0 + b[2]) - max(ax0, bx0)) * max(
            0.0, min(ay0 + a[3], by0 + b[3]) - max(ay0, by0)
        )
        union = a[2] * a[3] + b[2] * b[3] - inter
        return inter / union if union > 0 else 0.0

    matched, ious = 0, []
    unmatched_cv = len(ours)
    for tb in theirs:
        best = max((iou(tb, cb) for cb in ours), default=0.0)
        if best >= 0.5:
            matched += 1
            ious.append(best)
    summary = (
        f"parity: tpt-cv={len(theirs)} boxes, opencv={len(ours)} boxes, "
        f"matched(IoU>=0.5)={matched}"
    )
    if ious:
        summary += f", mean-IoU={sum(ious) / len(ious):.4f}, min-IoU={min(ious):.4f}"
    print(summary)

    # Composite: left = tpt-cv (red boxes on the shared input), right = OpenCV.
    left = cv2.imread(str(OUT_DIR / "tptcv_annotated.png"))
    if left is None:
        left = cv2.resize(img, (NET_INPUT, NET_INPUT))
        draw(left, [(b[0], b[1], b[2], b[3], 0.0) for b in theirs], (255, 0, 0))
    right = cv2.resize(img, (NET_INPUT, NET_INPUT))
    divider = np.full((NET_INPUT, 8, 3), 255, dtype=np.uint8)
    composite = np.hstack([left, divider, right])
    out_png = OUT_DIR / "side_by_side.png"
    cv2.imwrite(str(out_png), composite)
    print(f"wrote {out_png}")
    print(f"({unmatched_cv} opencv boxes total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
