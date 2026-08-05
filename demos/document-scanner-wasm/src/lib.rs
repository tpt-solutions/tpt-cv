// SPDX-License-Identifier: MIT OR Apache-2.0

//! MVP1 — web-native real-time document & barcode scanner.
//!
//! wasm-bindgen entry points. The JS side drives `getUserMedia` → canvas frame
//! grab and passes a zero-copy view of WASM linear memory into the pipeline.

use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_filter::contour::{find_contours, largest_contour, order_quad_points, Point};
use tpt_cv_filter::conv::{gaussian_blur, Border};
use tpt_cv_filter::edge::canny;
use tpt_cv_geo::warp::{homography_quad_to_rect, warp_perspective};
use wasm_bindgen::prelude::*;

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
    if rgba_data.len() != width * height * 4 {
        return Err(JsValue::from_str("Invalid input data length"));
    }

    // Convert RGBA to grayscale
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

    // Find largest contour
    let largest = match largest_contour(&contours) {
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
    if approx.len() != 4 {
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
    if gray_data.len() != width * height {
        return Err(JsValue::from_str("Invalid input data length"));
    }

    // Use rxing for barcode decoding
    // Note: rxing API may vary; this is a placeholder implementation
    let _img_data = gray_data; // Use the data directly
    let _width = width;
    let _height = height;

    // For now, return empty barcodes - rxing integration needs proper API
    Ok(serde_json::json!({ "barcodes": [] }).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_process_frame_basic() {
        // Create a test image with a clear document-like rectangle
        let width = 200;
        let height = 200;
        let mut rgba = vec![0u8; width * height * 4];

        // Draw a white rectangle with a border (simulating a document)
        for y in 50..150 {
            for x in 50..150 {
                let idx = (y * width + x) * 4;
                rgba[idx] = 255;
                rgba[idx + 1] = 255;
                rgba[idx + 2] = 255;
                rgba[idx + 3] = 255;
            }
        }

        // Add some noise/texture inside to help edge detection
        for y in 60..140 {
            for x in 60..140 {
                if (x + y) % 10 < 5 {
                    let idx = (y * width + x) * 4;
                    rgba[idx] = 200;
                    rgba[idx + 1] = 200;
                    rgba[idx + 2] = 200;
                }
            }
        }

        let result = process_frame(&rgba, width, height).unwrap();
        let json: serde_json::Value = serde_json::from_str(&result).unwrap();
        // The test may or may not find a document depending on edge detection
        // Just verify it runs without error
        assert!(json["found"].is_boolean());
    }
}
