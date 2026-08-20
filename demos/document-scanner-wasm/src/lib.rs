// SPDX-License-Identifier: MIT OR Apache-2.0

//! MVP1 — web-native real-time document & barcode scanner.
//!
//! wasm-bindgen entry points. The JS side drives `getUserMedia` → canvas frame
//! grab and passes a zero-copy view of WASM linear memory into the pipeline.

use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_filter::contour::{find_contours, order_quad_points, Contour, Point};
use tpt_cv_filter::conv::{gaussian_blur, Border};
use tpt_cv_filter::edge::canny;
use tpt_cv_geo::warp::{homography_quad_to_rect, warp_perspective};
use wasm_bindgen::prelude::*;

/// Hard upper bound on a single frame dimension, to keep the decode allocation
/// bounded (`MAX_FRAME_DIM * MAX_FRAME_DIM * 4` bytes) and avoid an OOM/DoS from
/// a hostile `getUserMedia`/JS caller.
const MAX_FRAME_DIM: usize = 1 << 16;

/// Decode an interleaved RGBA buffer into a single-channel `u8` grayscale
/// image, applying the BT.601 luma weights.
///
/// This is a pure function (no `wasm-bindgen` boundary, no `alloc`-only
/// dependencies beyond [`ImageBuf`]) so it can be unit-tested and fuzzed
/// independently of the browser. It validates the `width`/`height` against the
/// buffer length using checked multiplication before allocating, and rejects
/// dimensions that would drive an oversized allocation.
pub fn decode_rgba_to_gray(
    rgba_data: &[u8],
    width: usize,
    height: usize,
) -> Result<ImageBuf<u8, 1>, &'static str> {
    if width == 0 || height == 0 {
        return Err("frame dimensions must be non-zero");
    }
    if width > MAX_FRAME_DIM || height > MAX_FRAME_DIM {
        return Err("frame dimension exceeds maximum");
    }
    let needed = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(4))
        .ok_or("frame size overflows usize")?;
    if rgba_data.len() != needed {
        return Err("rgba buffer length does not match width*height*4");
    }
    let mut gray = ImageBuf::<u8, 1>::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 4;
            let r = rgba_data[idx] as f32;
            let g = rgba_data[idx + 1] as f32;
            let b = rgba_data[idx + 2] as f32;
            // BT.601 luma
            let y_val = (0.299 * r + 0.587 * g + 0.114 * b) as u8;
            gray.as_image_mut().set_pixel(x, y, Pixel::new([y_val]));
        }
    }
    Ok(gray)
}

/// Initialize the WASM module (panic hook for better error messages).
#[wasm_bindgen]
pub fn init() {
    #[cfg(feature = "console_error_panic_hook")]
    console_error_panic_hook::set_once();
}

/// Process a single frame for document detection.
///
/// Input: RGBA image data (Uint8ClampedArray) of size width × height.
/// Output: JSON string with detected document corners and warped image data.
#[wasm_bindgen]
pub fn process_frame(rgba_data: &[u8], width: usize, height: usize) -> Result<String, JsValue> {
    let gray = decode_rgba_to_gray(rgba_data, width, height).map_err(JsValue::from_str)?;

    // Gaussian blur
    let mut blurred = ImageBuf::<u8, 1>::new(width, height);
    gaussian_blur(
        &gray.as_image(),
        1.0,
        2,
        &mut blurred.as_image_mut(),
        Border::Replicate,
    );

    // Canny edge detection
    let mut edges = ImageBuf::<u8, 1>::new(width, height);
    canny(
        &blurred.as_image(),
        50.0,
        150.0,
        1.0,
        &mut edges.as_image_mut(),
    );

    // Find contours
    let contours = find_contours(&edges.as_image());
    if contours.is_empty() {
        return Ok(serde_json::json!({
            "found": false,
            "corners": [],
            "warped": null
        })
        .to_string());
    }

    // Select the largest contour that approximates to a quadrilateral (the
    // document). Picking by raw area would favour the background region, so we
    // require a 4-corner approximation and take the biggest such contour.
    let mut best: Option<Contour> = None;
    let mut best_area = 0.0f32;
    for c in &contours {
        let peri = c.perimeter();
        if peri < 1.0 {
            continue;
        }
        let al = c.approx_poly_dp(peri * 0.02).points.len();
        if al == 4 {
            let area = c.area().abs();
            if area > best_area {
                best_area = area;
                best = Some(c.clone());
            }
        }
    }
    let largest = match best {
        Some(c) => c,
        None => {
            return Ok(serde_json::json!({
                "found": false,
                "corners": [],
                "warped": null
            })
            .to_string());
        }
    };

    // Approximate to quadrilateral
    let peri = largest.perimeter();
    let approx = largest.approx_poly_dp(peri * 0.02);
    if approx.points.len() != 4 {
        return Ok(serde_json::json!({
            "found": false,
            "corners": [],
            "warped": null
        })
        .to_string());
    }

    // Order points: top-left, top-right, bottom-right, bottom-left
    let mut pts = [Point::new(0, 0); 4];
    for (i, p) in approx.points.iter().enumerate() {
        pts[i] = *p;
    }
    let ordered = order_quad_points(&pts);

    // Convert to f32 for homography
    let quad: [[f32; 2]; 4] = [
        [ordered[0].x as f32, ordered[0].y as f32],
        [ordered[1].x as f32, ordered[1].y as f32],
        [ordered[2].x as f32, ordered[2].y as f32],
        [ordered[3].x as f32, ordered[3].y as f32],
    ];

    // Compute output size (use the quad's bounding box)
    let min_x = quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let max_x = quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    let min_y = quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_y = quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let out_w = (max_x - min_x).round() as usize;
    let out_h = (max_y - min_y).round() as usize;

    // Compute homography from quad to rectangle
    let h = match homography_quad_to_rect(&quad, out_w as f32, out_h as f32) {
        Some(h) => h,
        None => {
            return Ok(serde_json::json!({
                "found": false,
                "corners": [],
                "warped": null
            })
            .to_string());
        }
    };

    // Warp the original grayscale image
    let mut warped = ImageBuf::<u8, 1>::new(out_w, out_h);
    warp_perspective(&gray.as_image(), &h, &mut warped.as_image_mut());

    // Prepare output
    let corners_json = serde_json::json!([
        {"x": ordered[0].x, "y": ordered[0].y},
        {"x": ordered[1].x, "y": ordered[1].y},
        {"x": ordered[2].x, "y": ordered[2].y},
        {"x": ordered[3].x, "y": ordered[3].y},
    ]);

    let warped_data: Vec<u8> = warped
        .as_image()
        .as_contiguous_slice()
        .unwrap_or(&[])
        .to_vec();

    Ok(serde_json::json!({
        "found": true,
        "corners": corners_json,
        "warped": {
            "width": out_w,
            "height": out_h,
            "data": warped_data
        }
    })
    .to_string())
}

/// Decode barcodes from a grayscale image.
#[wasm_bindgen]
pub fn decode_barcodes(gray_data: &[u8], width: usize, height: usize) -> Result<String, JsValue> {
    let needed = width
        .checked_mul(height)
        .ok_or_else(|| JsValue::from_str("frame size overflows usize"))?;
    if gray_data.len() != needed {
        return Err(JsValue::from_str("Invalid input data length"));
    }

    // Decode using rxing's luminance-based detector (auto-detects symbology).
    let results =
        rxing::helpers::detect_multiple_in_luma(gray_data.to_vec(), width as u32, height as u32)
            .unwrap_or_default();
    let barcodes: Vec<serde_json::Value> = results
        .iter()
        .map(|r| serde_json::json!({ "text": r.getText() }))
        .collect();
    Ok(serde_json::json!({ "barcodes": barcodes }).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build an RGBA buffer of `width × height` from a per-pixel color closure.
    fn make_rgba(width: usize, height: usize, fill: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
        let mut rgba = vec![0u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) * 4;
                let [r, g, b] = fill(x, y);
                rgba[idx] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
                rgba[idx + 3] = 255;
            }
        }
        rgba
    }

    #[test]
    fn test_process_frame_no_document() {
        // All-black image: there is nothing for Canny/contours to find.
        let width = 100;
        let height = 100;
        let rgba = make_rgba(width, height, |_, _| [0, 0, 0]);
        let result = process_frame(&rgba, width, height).unwrap();
        let json: serde_json::Value = serde_json::from_str(&result).unwrap();
        assert_eq!(json["found"], serde_json::json!(false));
    }

    #[test]
    fn test_process_frame_detects_document() {
        // A bright axis-aligned rectangle on a dark background — a "document".
        let width = 200;
        let height = 200;
        let rgba = make_rgba(width, height, |x, y| {
            if (40..160).contains(&x) && (40..160).contains(&y) {
                [255, 255, 255]
            } else {
                [0, 0, 0]
            }
        });

        let result = process_frame(&rgba, width, height).unwrap();
        let json: serde_json::Value = serde_json::from_str(&result).unwrap();

        assert_eq!(
            json["found"],
            serde_json::json!(true),
            "expected a document to be detected"
        );
        assert_eq!(json["corners"].as_array().unwrap().len(), 4);

        let w = json["warped"]["width"].as_u64().unwrap();
        let h = json["warped"]["height"].as_u64().unwrap();
        // The document spans 120×120 px; allow small border effects.
        assert!(w > 100 && h > 100, "warped size too small: {}x{}", w, h);

        let data = json["warped"]["data"].as_array().unwrap();
        assert_eq!(data.len(), (w * h) as usize);

        // The flattened page interior is bright white; the warp must have
        // produced a roughly uniform bright rectangle (no camera needed).
        let mean = data.iter().map(|v| v.as_u64().unwrap()).sum::<u64>() as f32 / data.len() as f32;
        assert!(mean > 200.0, "warped page not bright (mean={})", mean);
    }

    #[test]
    fn test_decode_qr() {
        // Encode a QR with rxing, rasterize to grayscale, then decode it —
        // exercises the full barcode path without a camera.
        use rxing::{BarcodeFormat, MultiFormatWriter, Writer};
        let matrix = MultiFormatWriter
            .encode("HELLO WORLD", &BarcodeFormat::QR_CODE, 200, 200)
            .unwrap();
        let w = matrix.getWidth() as usize;
        let h = matrix.getHeight() as usize;
        let mut gray = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                gray[y * w + x] = if matrix.get(x as u32, y as u32) {
                    0
                } else {
                    255
                };
            }
        }

        let result = decode_barcodes(&gray, w, h).unwrap();
        let json: serde_json::Value = serde_json::from_str(&result).unwrap();
        let texts: Vec<String> = json["barcodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["text"].as_str().unwrap().to_string())
            .collect();
        assert!(
            texts.iter().any(|t| t.contains("HELLO WORLD")),
            "decoded texts: {:?}",
            texts
        );
    }

    #[test]
    fn decode_rgba_to_gray_validation() {
        // Wrong buffer length is rejected.
        let bad = vec![0u8; 10];
        assert!(decode_rgba_to_gray(&bad, 2, 2).is_err());
        // Overflowing dimensions are rejected (checked multiplication).
        let tiny = vec![0u8; 4];
        assert!(decode_rgba_to_gray(&tiny, usize::MAX, usize::MAX).is_err());
        // Zero dimension is rejected.
        assert!(decode_rgba_to_gray(&[], 0, 4).is_err());
        // Valid frame decodes to a same-size grayscale image.
        let rgba = make_rgba(2, 3, |_, _| [10, 20, 30]);
        let gray = decode_rgba_to_gray(&rgba, 2, 3).unwrap();
        assert_eq!(gray.width(), 2);
        assert_eq!(gray.height(), 3);
    }
}
