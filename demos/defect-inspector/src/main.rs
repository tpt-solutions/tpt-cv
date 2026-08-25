// SPDX-License-Identifier: MIT OR Apache-2.0

//! MVP2 — high-throughput edge defect inspector over a *simulated* camera feed.
//!
//! Per the project decisions, no real industrial camera / vendor SDK is used.
//! Instead a procedural frame generator synthesizes high-resolution grayscale
//! frames and periodically injects artificial defects (micro-scratches and
//! missing components). The detector isolates these anomalies with a morphological
//! top-hat, segments them with connected components, and logs structured
//! CSV/JSON output. A sustained-throughput benchmark reports achieved FPS and
//! dropped-frame count at the configured target rate.

use frame_source::FrameSource;
use std::env;
use std::time::Instant;

use tpt_cv_core::image::{Image, ImageBuf};
use tpt_cv_core::pixel::Pixel;
use tpt_cv_filter::morphology::{close, Kernel};

/// One detected defect, in image coordinates.
#[derive(Debug, Clone)]
struct Detection {
    frame: usize,
    timestamp_ms: u64,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    classification: &'static str,
    confidence: f32,
}

/// Procedural, deterministic frame source that injects synthetic defects so the
/// pipeline can be validated from a clean checkout with no external fixtures.
struct FrameGenerator {
    width: usize,
    height: usize,
    frame: usize,
    seed: u64,
}

impl FrameGenerator {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            frame: 0,
            seed: 0x9E3779B97F4A7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        // xorshift64* — small, deterministic, dependency-free.
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.seed = self.seed.wrapping_mul(0x2545F4914F6CDD1D);
        self.seed
    }

    /// Produce the next frame as a contiguous `f32` grayscale buffer in `[0, 1]`.
    fn next_frame(&mut self) -> ImageBuf<f32, 1> {
        let mut img = ImageBuf::<f32, 1>::new(self.width, self.height);
        let f = self.frame;
        self.frame += 1;
        let (w, h) = (self.width, self.height);

        for y in 0..h {
            for x in 0..w {
                // Base part: a soft gradient plus faint speckle noise.
                let base = 0.55 + 0.15 * (x as f32 / w as f32 - 0.5);
                let noise = (((self.next_u64() & 0xFFFF) as f32) / 0xFFFF as f32 - 0.5) * 0.04;
                let mut v = base + noise;

                // A clean circular "component" pad in the center.
                let dx = x as f32 - w as f32 * 0.5;
                let dy = y as f32 - h as f32 * 0.5;
                if (dx * dx + dy * dy).sqrt() < (h as f32 * 0.18) {
                    v = 0.78;
                }

                img.as_image_mut()
                    .set_pixel(x, y, Pixel::new([v.clamp(0.0, 1.0)]));
            }
        }

        // Inject a synthetic defect every few frames.
        let kind = f % 7;
        if kind == 3 {
            // Micro-scratch: a thin diagonal dark line.
            let y0 = (h / 3) + (f % (h / 4));
            for t in 0..(w / 3) {
                let x = (w / 4 + t) % w;
                let y = (y0 + t / 4) % h;
                img.as_image_mut().set_pixel(x, y, Pixel::new([0.12]));
                if x + 1 < w {
                    img.as_image_mut().set_pixel(x + 1, y, Pixel::new([0.12]));
                }
            }
        } else if kind == 5 {
            // Missing component: a dark rectangular void.
            let bx = w / 2 + (f % (w / 5));
            let by = h / 2 - (f % (h / 6));
            for yy in by..(by + 22).min(h) {
                for xx in bx..(bx + 26).min(w) {
                    img.as_image_mut().set_pixel(xx, yy, Pixel::new([0.08]));
                }
            }
        }

        img
    }
}

/// The generator plugs into the shared demo-layer [`FrameSource`] abstraction
/// so the inspector pipeline can be driven by any future backend (recorded
/// sequences, async camera transports) without changes.
impl FrameSource for FrameGenerator {
    type Frame = ImageBuf<f32, 1>;

    fn next_frame(&mut self) -> Option<Self::Frame> {
        Some(FrameGenerator::next_frame(self))
    }

    fn size_hint(&self) -> Option<usize> {
        None // live simulated feed: unbounded
    }
}

/// Detect defects in a single grayscale frame.
///
/// Defects are dark anomalies (micro-scratches, missing components) sitting on a
/// bright part. We threshold the frame into a binary dark mask and clean it with
/// a morphological open (erode then dilate) to suppress speckle, then label the
/// remaining connected components.
fn detect(frame: &Image<f32, 1>, frame_index: usize, timestamp_ms: u64) -> Vec<Detection> {
    let (w, h) = (frame.width(), frame.height());

    // Threshold: anything well below the bright background is a candidate defect.
    let mut mask = ImageBuf::<f32, 1>::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = frame.pixel(x, y).scalar();
            let m = if v < 0.35 { 1.0 } else { 0.0 };
            mask.as_image_mut().set_pixel(x, y, Pixel::new([m]));
        }
    }

    // Morphological close (dilate then erode) connects thin scratches while
    // preserving the solid missing-component blobs; it also seals 1px gaps.
    let mut cleaned = ImageBuf::<f32, 1>::new(w, h);
    let mut scratch = ImageBuf::<f32, 1>::new(w, h);
    close(
        &mask.as_image(),
        Kernel::Square,
        &mut scratch.as_image_mut(),
        &mut cleaned.as_image_mut(),
    );

    // Connected-component labeling (4-connected flood fill) over the cleaned mask.
    let cleaned_slice = cleaned.as_image().as_slice().to_vec();
    let mut visited = vec![false; w * h];
    let mut detections = Vec::new();
    for start in 0..(w * h) {
        if visited[start] || cleaned_slice[start] <= 0.5 {
            continue;
        }
        // Flood fill this component, tracking its bounding box and area.
        let mut stack = vec![start];
        visited[start] = true;
        let mut min_x = usize::MAX;
        let mut min_y = usize::MAX;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut area = 0usize;
        while let Some(idx) = stack.pop() {
            let x = idx % w;
            let y = idx / w;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            area += 1;
            if x + 1 < w {
                let n = idx + 1;
                if !visited[n] && cleaned_slice[n] > 0.5 {
                    visited[n] = true;
                    stack.push(n);
                }
            }
            if x > 0 {
                let n = idx - 1;
                if !visited[n] && cleaned_slice[n] > 0.5 {
                    visited[n] = true;
                    stack.push(n);
                }
            }
            if y + 1 < h {
                let n = idx + w;
                if !visited[n] && cleaned_slice[n] > 0.5 {
                    visited[n] = true;
                    stack.push(n);
                }
            }
            if y > 0 {
                let n = idx - w;
                if !visited[n] && cleaned_slice[n] > 0.5 {
                    visited[n] = true;
                    stack.push(n);
                }
            }
        }

        let bw = (max_x - min_x) + 1;
        let bh = (max_y - min_y) + 1;
        if area < 4 {
            continue;
        }

        // Classify by the fill ratio (component area / bounding-box area). A thin
        // scratch is sparse (low fill) while a missing component is solid (high fill).
        let fill = area as f32 / (bw * bh) as f32;
        let (classification, confidence) = if fill < 0.4 {
            ("scratch", 0.9)
        } else if fill > 0.6 {
            ("missing_component", 0.85)
        } else {
            ("anomaly", 0.5)
        };

        detections.push(Detection {
            frame: frame_index,
            timestamp_ms,
            x: min_x,
            y: min_y,
            w: bw,
            h: bh,
            classification,
            confidence,
        });
    }
    detections
}

fn write_csv(path: &str, detections: &[Detection]) -> std::io::Result<()> {
    let mut s = String::from("frame,timestamp_ms,x,y,w,h,classification,confidence\n");
    for d in detections {
        s.push_str(&format!(
            "{},{},{},{},{},{},{},{:.3}\n",
            d.frame, d.timestamp_ms, d.x, d.y, d.w, d.h, d.classification, d.confidence
        ));
    }
    std::fs::write(path, s)
}

fn write_json(
    path: &str,
    detections: &[Detection],
    achieved_fps: f64,
    dropped: usize,
) -> std::io::Result<()> {
    let mut s = String::from("{\n  \"summary\": {\n");
    s.push_str(&format!(
        "    \"total_detections\": {},\n",
        detections.len()
    ));
    s.push_str(&format!("    \"achieved_fps\": {:.2},\n", achieved_fps));
    s.push_str(&format!("    \"dropped_frames\": {}\n", dropped));
    s.push_str("  },\n  \"detections\": [\n");
    for (i, d) in detections.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "\n    {{\"frame\": {}, \"timestamp_ms\": {}, \"x\": {}, \"y\": {}, \"w\": {}, \"h\": {}, \"classification\": \"{}\", \"confidence\": {:.3}}}",
            d.frame, d.timestamp_ms, d.x, d.y, d.w, d.h, d.classification, d.confidence
        ));
    }
    s.push_str("\n  ]\n}\n");
    std::fs::write(path, s)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let frames: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(120);
    let target_fps: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30.0);
    let width: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(640);
    let height: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(480);

    println!(
        "defect-inspector: {} frames @ target {} fps, {}x{}",
        frames, target_fps, width, height
    );

    let target_interval = if target_fps > 0.0 {
        1.0 / target_fps
    } else {
        0.0
    };

    let mut gen = FrameGenerator::new(width, height);
    let mut all_detections: Vec<Detection> = Vec::new();
    let mut dropped: usize = 0;
    let start = Instant::now();

    for f in 0..frames {
        let frame = match FrameSource::next_frame(&mut gen) {
            Some(frame) => frame,
            None => break,
        };
        let t0 = Instant::now();
        let ts_ms = (start.elapsed().as_secs_f64() * 1000.0) as u64;
        let found = detect(&frame.as_image(), f, ts_ms);
        all_detections.extend(found);

        let dt = t0.elapsed().as_secs_f64();
        if target_interval > 0.0 && dt > target_interval {
            dropped += 1;
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    let achieved_fps = if elapsed > 0.0 {
        frames as f64 / elapsed
    } else {
        0.0
    };

    println!(
        "processed {} frames in {:.3}s | achieved {:.2} fps | dropped {} | defects {}",
        frames,
        elapsed,
        achieved_fps,
        dropped,
        all_detections.len()
    );

    let _ = write_csv("defects.csv", &all_detections);
    let _ = write_json("defects.json", &all_detections, achieved_fps, dropped);
    println!("wrote defects.csv and defects.json");
}
