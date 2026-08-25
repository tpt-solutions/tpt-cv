// SPDX-License-Identifier: MIT OR Apache-2.0

//! AGILE corner detector.
//!
//! No canonical "AGILE" corner detector exists in mainstream CV literature
//! (the name appears in `spec.txt` next to FAST without a reference). This
//! module implements AGILE as an *A*ngle-*G*radient *I*ntegrated *L*ocal
//! *E*dge-response test: a corner is a pixel whose neighborhood carries both
//! strong gradient magnitude **and** high divergence of gradient directions
//! (edges have aligned gradients, corners do not). This makes it a genuine
//! complement to [`crate::fast`], which compares only ring intensities and is
//! blind to gradient structure on smooth ramps.
//!
//! The public API mirrors [`crate::fast`] (`agile_corners` /
//! `agile_corners_with_scores`, threshold + optional non-max suppression).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use tpt_cv_core::image::Image;
#[cfg(feature = "alloc")]
use tpt_cv_core::pixel::Sample;

#[cfg(feature = "alloc")]
use super::Point;

/// Half-width of the analysis window (`window = 2 * radius + 1`).
const RADIUS: i32 = 2;

/// Detect corners with the AGILE detector.
///
/// `threshold` is the minimum corner score (mean gradient magnitude times
/// angular divergence); scores are unbounded floats, so 10-50 is a reasonable
/// range for 8-bit imagery. With `nonmax_suppression`, only local 3x3 score
/// maxima are kept.
#[cfg(feature = "alloc")]
pub fn agile_corners<T: Sample>(
    src: &Image<'_, T, 1>,
    threshold: f32,
    nonmax_suppression: bool,
) -> Vec<Point> {
    let (corners, _scores) = agile_corners_with_scores(src, threshold, nonmax_suppression);
    corners
}

/// Detect corners with the AGILE detector, also returning each corner's score.
///
/// Scores are returned in the same order as the corner points.
#[cfg(feature = "alloc")]
pub fn agile_corners_with_scores<T: Sample>(
    src: &Image<'_, T, 1>,
    threshold: f32,
    nonmax_suppression: bool,
) -> (Vec<Point>, Vec<f32>) {
    let w = src.width();
    let h = src.height();
    // Need room for the Sobel kernel and the analysis window.
    if w < 7 || h < 7 {
        return (Vec::new(), Vec::new());
    }

    let mut corners = Vec::new();
    let mut scores = Vec::new();

    // Border margin covers both the Sobel kernel and the window.
    for y in (RADIUS + 1) as usize..(h - RADIUS as usize - 1) {
        for x in (RADIUS + 1) as usize..(w - RADIUS as usize - 1) {
            // Window statistics: integrated magnitude and the circular
            // resultant of *unit* gradient directions weighted by magnitude.
            let mut sum_mag = 0.0f32;
            let mut rx = 0.0f32;
            let mut ry = 0.0f32;
            let mut cnt = 0.0f32;
            for dy in -RADIUS..=RADIUS {
                for dx in -RADIUS..=RADIUS {
                    let nx = (x as i32 + dx) as usize;
                    let ny = (y as i32 + dy) as usize;
                    let gxc = sobel_x(src, nx, ny);
                    let gyc = sobel_y(src, nx, ny);
                    let mag = (gxc * gxc + gyc * gyc).sqrt();
                    sum_mag += mag;
                    if mag > 0.0 {
                        rx += gxc / mag;
                        ry += gyc / mag;
                        cnt += 1.0;
                    }
                }
            }
            if sum_mag <= 0.0 {
                continue;
            }
            // Divergence in [0, 1]: near 1 for opposing gradients (a corner),
            // near 0 for aligned gradients (an edge or ramp).
            let resultant = (rx * rx + ry * ry).sqrt() / cnt.max(1.0);
            let divergence = 1.0 - resultant;
            let win = ((2 * RADIUS + 1) * (2 * RADIUS + 1)) as f32;
            let mean_mag = sum_mag / win;
            if mean_mag < MAGNITUDE_FLOOR {
                continue;
            }
            let score = mean_mag * divergence;
            if score < threshold {
                continue;
            }

            corners.push(Point::new(x as i32, y as i32));
            scores.push(score);
        }
    }

    if nonmax_suppression {
        return nonmax_suppress(corners, scores);
    }
    (corners, scores)
}

/// Minimum mean gradient magnitude inside the window for a corner candidate.
const MAGNITUDE_FLOOR: f32 = 4.0;

/// Keep only points whose score is not dominated by a neighbor within one
/// pixel.
#[cfg(feature = "alloc")]
fn nonmax_suppress(corners: Vec<Point>, scores: Vec<f32>) -> (Vec<Point>, Vec<f32>) {
    let mut kept_c = Vec::with_capacity(corners.len());
    let mut kept_s = Vec::with_capacity(scores.len());
    for (i, p) in corners.iter().enumerate() {
        let s = scores[i];
        let mut is_max = true;
        for (j, q) in corners.iter().enumerate() {
            if i != j && scores[j] > s && (q.x - p.x).abs() <= 1 && (q.y - p.y).abs() <= 1 {
                is_max = false;
                break;
            }
        }
        if is_max {
            kept_c.push(*p);
            kept_s.push(s);
        }
    }
    (kept_c, kept_s)
}

/// Horizontal Sobel response at `(x, y)` scaled into sample units.
#[cfg(feature = "alloc")]
fn sobel_x<T: Sample>(src: &Image<'_, T, 1>, x: usize, y: usize) -> f32 {
    let v = |dx: i32, dy: i32| -> f32 {
        src.pixel((x as i32 + dx) as usize, (y as i32 + dy) as usize)
            .scalar()
            .as_f32()
    };
    (v(1, -1) + 2.0 * v(1, 0) + v(1, 1)) - (v(-1, -1) + 2.0 * v(-1, 0) + v(-1, 1))
}

/// Vertical Sobel response at `(x, y)` scaled into sample units.
#[cfg(feature = "alloc")]
fn sobel_y<T: Sample>(src: &Image<'_, T, 1>, x: usize, y: usize) -> f32 {
    let v = |dx: i32, dy: i32| -> f32 {
        src.pixel((x as i32 + dx) as usize, (y as i32 + dy) as usize)
            .scalar()
            .as_f32()
    };
    (v(-1, 1) + 2.0 * v(0, 1) + v(1, 1)) - (v(-1, -1) + 2.0 * v(0, -1) + v(1, -1))
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    #[test]
    fn agile_debug_scores() {
        const N: usize = 40;
        let mut src = ImageBuf::<u8, 1>::new(N, N);
        for y in 0..N {
            for x in 0..N {
                let inside = (10..30).contains(&x) && (10..30).contains(&y);
                let v = if inside { 255u8 } else { 0u8 };
                src.as_image_mut().set_pixel(x, y, Pixel::new([v]));
            }
        }
        let img = src.as_image();
        println!(
            "probe px(9,15)={} px(10,15)={} sobelx(10,15)={} sobely(15,10)={}",
            img.pixel(9, 15).scalar().as_f32(),
            img.pixel(10, 15).scalar().as_f32(),
            sobel_x(&img, 10, 15),
            sobel_y(&img, 15, 10),
        );
        let (corners, scores) = agile_corners_with_scores(&src.as_image(), 0.0, false);
        let mut best = 0.0f32;
        for (c, s) in corners.iter().zip(scores.iter()) {
            best = best.max(*s);
            let _ = c;
        }
        println!("count={} best_score={best}", corners.len());
    }

    /// A white square on black has four true corners; AGILE must report
    /// detections near all four square corners and nothing far from them.
    #[test]
    fn agile_detects_square_corners() {
        const N: usize = 40;
        let mut src = ImageBuf::<u8, 1>::new(N, N);
        for y in 0..N {
            for x in 0..N {
                let inside = (10..30).contains(&x) && (10..30).contains(&y);
                let v = if inside { 255u8 } else { 0u8 };
                src.as_image_mut().set_pixel(x, y, Pixel::new([v]));
            }
        }

        let (corners, scores) = agile_corners_with_scores(&src.as_image(), 20.0, false);
        assert_eq!(corners.len(), scores.len());
        assert!(
            !corners.is_empty(),
            "white square should produce AGILE detections"
        );

        for [cx, cy] in [[10i32, 10], [29, 10], [10, 29], [29, 29]] {
            let found = corners
                .iter()
                .any(|p| (p.x - cx).abs() <= 3 && (p.y - cy).abs() <= 3);
            assert!(found, "no AGILE detection near square corner ({cx},{cy})");
        }

        for p in &corners {
            assert!(
                (8..32).contains(&p.x) && (8..32).contains(&p.y),
                "detection at ({},{}) far from square",
                p.x,
                p.y
            );
        }

        // Non-max suppression keeps only local maxima but not everything.
        let (suppressed, sscores) = agile_corners_with_scores(&src.as_image(), 20.0, true);
        assert!(!suppressed.is_empty(), "NMS dropped all detections");
        assert_eq!(suppressed.len(), sscores.len());
        assert!(suppressed.len() <= corners.len());
    }

    #[test]
    fn agile_flat_image_has_no_corners() {
        let src = ImageBuf::with_value(24, 24, 128u8);
        let corners = agile_corners(&src.as_image(), 5.0, true);
        assert!(corners.is_empty(), "flat image has no corners");
    }

    #[test]
    fn agile_small_images_return_empty() {
        let src = ImageBuf::<u8, 1>::new(5, 5);
        assert!(agile_corners(&src.as_image(), 1.0, false).is_empty());
    }
}
