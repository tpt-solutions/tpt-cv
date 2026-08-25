// SPDX-License-Identifier: MIT OR Apache-2.0

//! OpenCV parity demo (tpt-cv side): run Tiny-YOLOv2 through `tpt-cv-dnn` and
//! write detections + an annotated PNG into `target/opencv_parity/`.
//!
//! Paired with `tools/opencv_parity_demo.py`, which runs the same model
//! through OpenCV's `cv2.dnn` and composites a side-by-side comparison with
//! a numeric IoU diff summary.
//!
//! Usage:
//! ```text
//! cargo run -p tpt-cv-cli --example opencv_parity_demo -- \
//!     target/opencv_parity/tiny-yolov2.onnx <input image>
//! ```

use std::path::Path;

use tpt_cv_dnn::{DataType, Session, Tensor};

const NET_INPUT: usize = 416;
const GRID: usize = 13;
const ANCHORS: [(f32, f32); 5] = [
    (1.08, 1.19),
    (3.42, 4.41),
    (6.63, 11.38),
    (9.42, 5.11),
    (16.62, 10.52),
];
const SCORE_THRESHOLD: f32 = 0.30;
const NMS_IOU: f32 = 0.45;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Clone, Copy)]
struct Detection {
    // Normalized [0, 1] center-x, center-y, width, height.
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    score: f32,
}

/// Intersection-over-union of two normalized center-format boxes.
fn iou(a: &Detection, b: &Detection) -> f32 {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.w / 2.0).min(b.x + b.w / 2.0);
    let y1 = (a.y + a.h / 2.0).min(b.y + b.h / 2.0);
    let inter = (x1 - x0).max(0.0) * ((y1 - y0).max(0.0));
    let union = a.w * a.h + b.w * b.h - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

fn nms(mut dets: Vec<Detection>) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut kept: Vec<Detection> = Vec::new();
    for d in &dets {
        if kept.iter().all(|k| iou(k, d) < NMS_IOU) {
            kept.push(*d);
        }
    }
    kept
}

fn run(model_path: &str, image_path: &str) -> Result<(), String> {
    let out_dir = Path::new("target").join("opencv_parity");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir: {e}"))?;

    // Load and resize to the 416x416 network input.
    let img = image::open(image_path).map_err(|e| format!("open `{image_path}`: {e}"))?;
    let resized = img.resize_exact(
        NET_INPUT as u32,
        NET_INPUT as u32,
        image::imageops::FilterType::Triangle,
    );
    let raw = resized.to_rgb8().into_raw();

    // Run inference.
    let session = Session::from_file(model_path).map_err(|e| format!("{e}"))?;
    println!("loaded {model_path} (backend={})", session.backend_name());
    let input_name = session
        .input_names()
        .first()
        .ok_or("model declares no inputs")?
        .clone();
    // HWC interleaved RGB -> planar CHW, scaled to [0, 1].
    let chw: Vec<f32> = (0..3)
        .flat_map(|c| raw.iter().skip(c).step_by(3).copied())
        .map(|v| f32::from(v) / 255.0)
        .collect();
    let tensor = Tensor::from_data(DataType::Float, &[1, 3, NET_INPUT, NET_INPUT], chw)
        .map_err(|e| format!("{e}"))?;
    let outputs = session
        .run(&[(input_name, tensor)])
        .map_err(|e| format!("{e}"))?;
    let out = outputs.first().ok_or("model returned no outputs")?;
    println!("output shape {:?}", out.shape());

    // Decode Tiny-YOLOv2: output is [1, 125, 13, 13]; channel layout per cell
    // is 5 anchors of (tx, ty, tw, th, to, class-20).
    let data = out.data();
    let side = out.shape().get(2).copied().unwrap_or(GRID);
    let chan_at = |cy: usize, cx: usize, ch: usize| -> f32 { data[(ch * side + cy) * side + cx] };

    let mut dets: Vec<Detection> = Vec::new();
    for cy in 0..side {
        for cx in 0..side {
            for (b, &(aw, ah)) in ANCHORS.iter().enumerate() {
                let base = b * (5 + 20);
                let obj = sigmoid(chan_at(cy, cx, base + 4));
                let class_best = (0..20)
                    .map(|c| chan_at(cy, cx, base + 5 + c))
                    .fold(0.0f32, f32::max);
                let score = obj * class_best;
                if score < SCORE_THRESHOLD {
                    continue;
                }
                let tx = sigmoid(chan_at(cy, cx, base));
                let ty = sigmoid(chan_at(cy, cx, base + 1));
                let tw = chan_at(cy, cx, base + 2);
                let th = chan_at(cy, cx, base + 3);
                dets.push(Detection {
                    x: (cx as f32 + tx) / side as f32,
                    y: (cy as f32 + ty) / side as f32,
                    w: aw * tw.exp() / NET_INPUT as f32,
                    h: ah * th.exp() / NET_INPUT as f32,
                    score,
                });
            }
        }
    }
    let kept = nms(dets);
    println!("{} detections after NMS", kept.len());

    // Persist normalized detections for the Python parity script.
    let txt = kept
        .iter()
        .map(|d| format!("{:.6} {:.6} {:.6} {:.6} {:.6}", d.x, d.y, d.w, d.h, d.score))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(out_dir.join("tptcv_detections.txt"), txt)
        .map_err(|e| format!("write detections: {e}"))?;

    // Annotated RGB render with red boxes.
    let mut annotated = raw.clone();
    draw_boxes(&mut annotated, &kept);
    image::RgbImage::from_raw(NET_INPUT as u32, NET_INPUT as u32, annotated)
        .ok_or("bad annotated buffer")?
        .save(out_dir.join("tptcv_annotated.png"))
        .map_err(|e| format!("save annotated: {e}"))?;

    println!("wrote {}", out_dir.join("tptcv_detections.txt").display());
    Ok(())
}

/// Draw axis-aligned red boxes on an interleaved RGB8 buffer.
fn draw_boxes(buf: &mut [u8], dets: &[Detection]) {
    let (w, h) = (NET_INPUT, NET_INPUT);
    for d in dets {
        let x0 = ((d.x - d.w / 2.0) * w as f32) as isize;
        let y0 = ((d.y - d.h / 2.0) * h as f32) as isize;
        let x1 = ((d.x + d.w / 2.0) * w as f32) as isize;
        let y1 = ((d.y + d.h / 2.0) * h as f32) as isize;
        let put = |buf: &mut [u8], x: isize, y: isize| {
            if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
                return;
            }
            let idx = (y as usize * w + x as usize) * 3;
            buf[idx] = 255;
            buf[idx + 1] = 0;
            buf[idx + 2] = 0;
        };
        for x in x0..=x1 {
            put(buf, x, y0);
            put(buf, x, y1);
        }
        for y in y0..=y1 {
            put(buf, x0, y);
            put(buf, x1, y);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: opencv_parity_demo <model.onnx> <input image>");
        std::process::exit(1);
    }
    if let Err(e) = run(&args[1], &args[2]) {
        eprintln!("opencv_parity_demo: {e}");
        std::process::exit(1);
    }
}
