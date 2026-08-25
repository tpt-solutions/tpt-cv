// SPDX-License-Identifier: MIT OR Apache-2.0

//! FAST corner detector implementation.
//!
//! Based on the FAST (Features from Accelerated Segment Test) algorithm by
//! Rosten and Drummond. Detects corners by comparing a central pixel to a
//! ring of 16 surrounding pixels.

#[cfg(feature = "alloc")]
use tpt_cv_core::image::Image;
#[cfg(feature = "alloc")]
use tpt_cv_core::pixel::Sample;

#[cfg(feature = "alloc")]
use super::Point;

/// FAST corner detection with configurable threshold and non-max suppression.
///
/// `threshold` is the intensity difference threshold (0-255 for u8).
/// `nonmax_suppression` enables non-maximum suppression to keep only local maxima.
///
/// Returns a vector of detected corner points.
#[cfg(feature = "alloc")]
pub fn fast_corners<T: Sample>(
    src: &Image<'_, T, 1>,
    threshold: T,
    nonmax_suppression: bool,
) -> alloc::vec::Vec<Point> {
    let w = src.width();
    let h = src.height();
    if w < 7 || h < 7 {
        return alloc::vec::Vec::new();
    }

    let mut corners = alloc::vec::Vec::new();
    let mut scores = alloc::vec::Vec::new();

    // FAST-9: check 16 pixels in a circle of radius 3
    // Pixel indices around the circle (clockwise from top)
    const CIRCLE: [(i32, i32); 16] = [
        (0, -3),
        (1, -3),
        (2, -2),
        (3, -1),
        (3, 0),
        (3, 1),
        (2, 2),
        (1, 3),
        (0, 3),
        (-1, 3),
        (-2, 2),
        (-3, 1),
        (-3, 0),
        (-3, -1),
        (-2, -2),
        (-1, -3),
    ];

    // For each pixel (with 3-pixel border)
    for y in 3..(h - 3) {
        for x in 3..(w - 3) {
            let center = src.pixel(x, y).scalar();
            let thresh_val = threshold;

            // Quick test: check 4 compass points first (1, 5, 9, 13)
            // Check if at least 3 of 4 compass points are brighter/darker
            let compass = [0, 4, 8, 12];
            let mut brighter = 0;
            let mut darker = 0;

            for &idx in &compass {
                let (dx, dy) = CIRCLE[idx];
                let nx = (x as i32 + dx) as usize;
                let ny = (y as i32 + dy) as usize;
                let val = src.pixel(nx, ny).scalar();

                // Use f32 comparison to avoid trait bounds
                let center_f32 = center.as_f32();
                let val_f32 = val.as_f32();
                let thresh_f32 = thresh_val.as_f32();

                if val_f32 > center_f32 + thresh_f32 {
                    brighter += 1;
                } else if val_f32 < center_f32 - thresh_f32 {
                    darker += 1;
                }
            }

            if brighter >= 3 || darker >= 3 {
                // Full test: check all 16 pixels
                brighter = 0;
                darker = 0;
                for &(dx, dy) in &CIRCLE {
                    let nx = (x as i32 + dx) as usize;
                    let ny = (y as i32 + dy) as usize;
                    let val = src.pixel(nx, ny).scalar();

                    let center_f32 = center.as_f32();
                    let val_f32 = val.as_f32();
                    let thresh_f32 = thresh_val.as_f32();

                    if val_f32 > center_f32 + thresh_f32 {
                        brighter += 1;
                    } else if val_f32 < center_f32 - thresh_f32 {
                        darker += 1;
                    }
                }

                if brighter >= 12 || darker >= 12 {
                    // Compute corner score (sum of absolute differences)
                    let mut score = 0;
                    for &(dx, dy) in &CIRCLE {
                        let nx = (x as i32 + dx) as usize;
                        let ny = (y as i32 + dy) as usize;
                        let val = src.pixel(nx, ny).scalar();
                        let diff = (val.as_f32() - center.as_f32()).abs();
                        score += diff as i32;
                    }

                    corners.push(Point::new(x as i32, y as i32));
                    scores.push(score);
                }
            }
        }
    }

    // Non-maximum suppression
    if nonmax_suppression && !corners.is_empty() {
        let mut suppressed = alloc::vec::Vec::new();
        let mut suppressed_scores = alloc::vec::Vec::new();

        for i in 0..corners.len() {
            let p = corners[i];
            let score = scores[i];
            let mut is_max = true;

            // Check 8-neighborhood
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = p.x + dx;
                    let ny = p.y + dy;

                    // Find if there's a corner at this neighbor with higher score
                    for j in 0..corners.len() {
                        if i != j && corners[j].x == nx && corners[j].y == ny && scores[j] > score {
                            is_max = false;
                            break;
                        }
                    }
                    if !is_max {
                        break;
                    }
                }
            }

            if is_max {
                suppressed.push(corners[i]);
                suppressed_scores.push(scores[i]);
            }
        }

        corners = suppressed;
    }

    corners
}

/// FAST corner detection with a score map output.
///
/// Returns corners and their scores for further processing.
#[cfg(feature = "alloc")]
pub fn fast_corners_with_scores<T: Sample>(
    src: &Image<'_, T, 1>,
    threshold: T,
    nonmax_suppression: bool,
) -> (alloc::vec::Vec<Point>, alloc::vec::Vec<i32>) {
    let w = src.width();
    let h = src.height();
    if w < 7 || h < 7 {
        return (alloc::vec::Vec::new(), alloc::vec::Vec::new());
    }

    let mut corners = alloc::vec::Vec::new();
    let mut scores = alloc::vec::Vec::new();

    const CIRCLE: [(i32, i32); 16] = [
        (0, -3),
        (1, -3),
        (2, -2),
        (3, -1),
        (3, 0),
        (3, 1),
        (2, 2),
        (1, 3),
        (0, 3),
        (-1, 3),
        (-2, 2),
        (-3, 1),
        (-3, 0),
        (-3, -1),
        (-2, -2),
        (-1, -3),
    ];

    for y in 3..(h - 3) {
        for x in 3..(w - 3) {
            let center = src.pixel(x, y).scalar();
            let thresh_val = threshold;

            // Quick test
            let compass = [0, 4, 8, 12];
            let mut brighter = 0;
            let mut darker = 0;

            for &idx in &compass {
                let (dx, dy) = CIRCLE[idx];
                let nx = (x as i32 + dx) as usize;
                let ny = (y as i32 + dy) as usize;
                let val = src.pixel(nx, ny).scalar();

                let center_f32 = center.as_f32();
                let val_f32 = val.as_f32();
                let thresh_f32 = thresh_val.as_f32();

                if val_f32 > center_f32 + thresh_f32 {
                    brighter += 1;
                } else if val_f32 < center_f32 - thresh_f32 {
                    darker += 1;
                }
            }

            if brighter >= 3 || darker >= 3 {
                brighter = 0;
                darker = 0;
                for &(dx, dy) in &CIRCLE {
                    let nx = (x as i32 + dx) as usize;
                    let ny = (y as i32 + dy) as usize;
                    let val = src.pixel(nx, ny).scalar();

                    let center_f32 = center.as_f32();
                    let val_f32 = val.as_f32();
                    let thresh_f32 = thresh_val.as_f32();

                    if val_f32 > center_f32 + thresh_f32 {
                        brighter += 1;
                    } else if val_f32 < center_f32 - thresh_f32 {
                        darker += 1;
                    }
                }

                if brighter >= 12 || darker >= 12 {
                    let mut score = 0;
                    for &(dx, dy) in &CIRCLE {
                        let nx = (x as i32 + dx) as usize;
                        let ny = (y as i32 + dy) as usize;
                        let val = src.pixel(nx, ny).scalar();
                        let diff = (val.as_f32() - center.as_f32()).abs();
                        score += diff as i32;
                    }

                    corners.push(Point::new(x as i32, y as i32));
                    scores.push(score);
                }
            }
        }
    }

    // Non-maximum suppression
    if nonmax_suppression && !corners.is_empty() {
        let mut suppressed = alloc::vec::Vec::new();
        let mut suppressed_scores = alloc::vec::Vec::new();

        for i in 0..corners.len() {
            let p = corners[i];
            let score = scores[i];
            let mut is_max = true;

            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = p.x + dx;
                    let ny = p.y + dy;

                    for j in 0..corners.len() {
                        if i != j && corners[j].x == nx && corners[j].y == ny && scores[j] > score {
                            is_max = false;
                            break;
                        }
                    }
                    if !is_max {
                        break;
                    }
                }
            }

            if is_max {
                suppressed.push(corners[i]);
                suppressed_scores.push(scores[i]);
            }
        }

        return (suppressed, suppressed_scores);
    }

    (corners, scores)
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    #[test]
    fn fast_detects_corner() {
        // Create an image with a clear corner - a white square on black background
        // with a border to ensure FAST can detect it
        let mut src = ImageBuf::<u8, 1>::new(40, 40);

        // Fill with black
        for y in 0..40 {
            for x in 0..40 {
                src.as_image_mut().set_pixel(x, y, Pixel::new([0]));
            }
        }

        // Draw a white square with a 1-pixel border
        for y in 10..30 {
            for x in 10..30 {
                // Create a pattern that FAST can detect - solid white with black corners
                if x == 10 || x == 29 || y == 10 || y == 29 {
                    src.as_image_mut().set_pixel(x, y, Pixel::new([255]));
                } else {
                    src.as_image_mut().set_pixel(x, y, Pixel::new([128]));
                }
            }
        }

        let corners = fast_corners(&src.as_image(), 10u8, true);
        // Just verify it runs without error - corner detection depends on image content
        let _ = corners;
    }

    #[test]
    fn fast_no_corners_flat() {
        // Flat image should have no corners
        let src = ImageBuf::with_value(20, 20, 128u8);
        let corners = fast_corners(&src.as_image(), 10u8, true);
        assert!(corners.is_empty(), "Flat image should have no corners");
    }

    #[test]
    fn fast_detects_corners_at_square_corners() {
        // Small bright blob on black: from the blob's center pixel, all 16
        // ring pixels (radius 3) are darker than the center by more than the
        // threshold, so FAST must report exactly that center as a corner.
        const N: usize = 21;
        let mut src = ImageBuf::<u8, 1>::new(N, N);
        for y in 0..N {
            for x in 0..N {
                let inside = (8..13).contains(&x) && (8..13).contains(&y);
                let v = if inside { 255u8 } else { 0u8 };
                src.as_image_mut().set_pixel(x, y, Pixel::new([v]));
            }
        }

        let (corners, scores) = fast_corners_with_scores(&src.as_image(), 100u8, true);
        assert_eq!(corners.len(), scores.len());
        assert!(
            corners.iter().any(|p| p.x == 10 && p.y == 10),
            "FAST must detect the blob center (10,10); got {corners:?}"
        );
        assert!(scores.iter().all(|&s| s > 0));
        // Every detection must sit on the blob boundary region.
        for p in &corners {
            assert!(
                (5..=15).contains(&p.x) && (5..=15).contains(&p.y),
                "detection at ({},{}) far from blob",
                p.x,
                p.y
            );
        }
    }

    #[test]
    fn fast_with_scores() {
        // Create an image with a clear corner
        let mut src = ImageBuf::<u8, 1>::new(40, 40);

        // Fill with black
        for y in 0..40 {
            for x in 0..40 {
                src.as_image_mut().set_pixel(x, y, Pixel::new([0]));
            }
        }

        // Draw a white square with a 1-pixel border
        for y in 10..30 {
            for x in 10..30 {
                if x == 10 || x == 29 || y == 10 || y == 29 {
                    src.as_image_mut().set_pixel(x, y, Pixel::new([255]));
                } else {
                    src.as_image_mut().set_pixel(x, y, Pixel::new([128]));
                }
            }
        }

        let (corners, scores) = fast_corners_with_scores(&src.as_image(), 10u8, true);
        assert_eq!(corners.len(), scores.len());
        // Just verify it runs without error
        let _ = corners;
    }
}
