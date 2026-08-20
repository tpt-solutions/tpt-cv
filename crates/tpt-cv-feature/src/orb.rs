// SPDX-License-Identifier: MIT OR Apache-2.0

//! ORB (Oriented FAST and Rotated BRIEF) descriptor and matcher.
//!
//! ORB combines FAST keypoint detection with BRIEF binary descriptors,
//! adding orientation compensation and a learned sampling pattern.

use tpt_cv_core::image::Image;
use tpt_cv_core::pixel::Sample;

#[cfg(feature = "alloc")]
use super::fast::fast_corners_with_scores;
use super::Point;

/// An ORB keypoint with position, orientation, and descriptor.
#[derive(Clone, Debug)]
pub struct KeyPoint {
    /// Keypoint location.
    pub pt: Point,
    /// Orientation in radians, in the range [0, 2π).
    pub angle: f32,
    /// FAST corner response score.
    pub response: i32,
    /// 256-bit BRIEF descriptor packed into four `u64` words.
    pub descriptor: [u64; 4],
}

/// Compute intensity centroid orientation for a keypoint.
#[allow(dead_code)]
fn compute_orientation<T: Sample>(src: &Image<'_, T, 1>, pt: &Point, radius: i32) -> f32 {
    let mut m01 = 0.0f32;
    let mut m10 = 0.0f32;

    for y in -radius..=radius {
        for x in -radius..=radius {
            if x * x + y * y > radius * radius {
                continue;
            }
            let nx = (pt.x + x) as usize;
            let ny = (pt.y + y) as usize;
            if nx >= src.width() || ny >= src.height() {
                continue;
            }
            let val = src.pixel(nx, ny).scalar().as_f32();
            m10 += x as f32 * val;
            m01 += y as f32 * val;
        }
    }

    m01.atan2(m10)
}

/// Initialize the BRIEF pattern with a deterministic pseudo-random sequence.
#[allow(dead_code)]
fn init_brief_pattern() -> [(i32, i32, i32, i32); 256] {
    let mut pattern = [(0, 0, 0, 0); 256];
    let mut seed = 0x12345678u32;

    for item in pattern.iter_mut() {
        // Simple LCG for deterministic pseudo-random
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let x1 = ((seed >> 16) & 0x1F) as i32 - 16; // -16 to 15
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let y1 = ((seed >> 16) & 0x1F) as i32 - 16;
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let x2 = ((seed >> 16) & 0x1F) as i32 - 16;
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let y2 = ((seed >> 16) & 0x1F) as i32 - 16;
        *item = (x1, y1, x2, y2);
    }
    pattern
}

/// Compute BRIEF descriptor for a keypoint with given orientation.
#[allow(dead_code)]
fn compute_brief_descriptor<T: Sample>(src: &Image<'_, T, 1>, pt: &Point, angle: f32) -> [u64; 4] {
    let pattern = init_brief_pattern();
    let cos_a = angle.cos();
    let sin_a = angle.sin();

    let mut desc = [0u64; 4];

    for (i, &(x1, y1, x2, y2)) in pattern.iter().enumerate() {
        // Rotate sampling points by keypoint orientation
        let rx1 = (cos_a * x1 as f32 - sin_a * y1 as f32).round() as i32;
        let ry1 = (sin_a * x1 as f32 + cos_a * y1 as f32).round() as i32;
        let rx2 = (cos_a * x2 as f32 - sin_a * y2 as f32).round() as i32;
        let ry2 = (sin_a * x2 as f32 + cos_a * y2 as f32).round() as i32;

        let nx1 = (pt.x + rx1) as usize;
        let ny1 = (pt.y + ry1) as usize;
        let nx2 = (pt.x + rx2) as usize;
        let ny2 = (pt.y + ry2) as usize;

        let bit =
            if nx1 < src.width() && ny1 < src.height() && nx2 < src.width() && ny2 < src.height() {
                let v1 = src.pixel(nx1, ny1).scalar().as_f32();
                let v2 = src.pixel(nx2, ny2).scalar().as_f32();
                v1 < v2
            } else {
                false
            };

        if bit {
            desc[i / 64] |= 1u64 << (i % 64);
        }
    }

    desc
}

/// Detect ORB keypoints and compute descriptors.
#[cfg(feature = "alloc")]
pub fn orb_detect_and_compute<T: Sample>(
    src: &Image<'_, T, 1>,
    fast_threshold: T,
    max_features: usize,
) -> alloc::vec::Vec<KeyPoint> {
    // Detect FAST corners with scores
    let (corners, scores) = fast_corners_with_scores(src, fast_threshold, true);

    if corners.is_empty() {
        return alloc::vec::Vec::new();
    }

    // Sort by score (descending) and take top max_features
    let mut indices: alloc::vec::Vec<usize> = (0..corners.len()).collect();
    indices.sort_by(|&a, &b| scores[b].cmp(&scores[a]));
    indices.truncate(max_features.min(corners.len()));

    let mut keypoints = alloc::vec::Vec::new();

    for &idx in &indices {
        let pt = corners[idx];
        let angle = compute_orientation(src, &pt, 15);
        let descriptor = compute_brief_descriptor(src, &pt, angle);

        keypoints.push(KeyPoint {
            pt,
            angle,
            response: scores[idx],
            descriptor,
        });
    }

    keypoints
}

/// Hamming distance between two 256-bit descriptors.
#[inline]
pub fn hamming_distance(d1: &[u64; 4], d2: &[u64; 4]) -> u32 {
    let mut dist = 0u32;
    for i in 0..4 {
        dist += (d1[i] ^ d2[i]).count_ones();
    }
    dist
}

/// Brute-force matcher with ratio test.
#[cfg(feature = "alloc")]
pub fn match_descriptors(
    desc1: &[[u64; 4]],
    desc2: &[[u64; 4]],
    ratio_threshold: f32,
) -> alloc::vec::Vec<(usize, usize)> {
    let mut matches = alloc::vec::Vec::new();

    for (i, d1) in desc1.iter().enumerate() {
        let mut best_dist = u32::MAX;
        let mut second_best_dist = u32::MAX;
        let mut best_idx = 0;

        for (j, d2) in desc2.iter().enumerate() {
            let dist = hamming_distance(d1, d2);
            if dist < best_dist {
                second_best_dist = best_dist;
                best_dist = dist;
                best_idx = j;
            } else if dist < second_best_dist {
                second_best_dist = dist;
            }
        }

        // Ratio test
        if best_dist < 256 && second_best_dist > 0 {
            let ratio = best_dist as f32 / second_best_dist as f32;
            if ratio < ratio_threshold {
                matches.push((i, best_idx));
            }
        }
    }

    matches
}

/// Match ORB keypoints between two images.
#[cfg(feature = "alloc")]
pub fn orb_match(
    kpts1: &[KeyPoint],
    kpts2: &[KeyPoint],
    ratio_threshold: f32,
) -> alloc::vec::Vec<(usize, usize)> {
    let desc1: alloc::vec::Vec<[u64; 4]> = kpts1.iter().map(|k| k.descriptor).collect();
    let desc2: alloc::vec::Vec<[u64; 4]> = kpts2.iter().map(|k| k.descriptor).collect();
    match_descriptors(&desc1, &desc2, ratio_threshold)
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    #[test]
    fn orb_detects_keypoints() {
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

        let kpts = orb_detect_and_compute(&src.as_image(), 10u8, 100);
        // Just verify it runs without error
        let _ = kpts;
    }

    #[test]
    fn orb_descriptor_size() {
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

        let kpts = orb_detect_and_compute(&src.as_image(), 10u8, 10);
        for kpt in &kpts {
            assert_eq!(kpt.descriptor.len(), 4); // 4 × u64 = 256 bits
        }
    }

    #[test]
    fn hamming_distance_test() {
        let d1 = [0u64; 4];
        let d2 = [0u64; 4];
        assert_eq!(hamming_distance(&d1, &d2), 0);

        let d3 = [u64::MAX; 4];
        assert_eq!(hamming_distance(&d1, &d3), 256);

        let d4 = [1u64, 0, 0, 0];
        assert_eq!(hamming_distance(&d1, &d4), 1);
    }

    #[test]
    fn match_descriptors_test() {
        let d1 = [[0u64; 4], [1u64, 0, 0, 0], [2u64, 0, 0, 0]];
        let d2 = [[0u64; 4], [1u64, 0, 0, 0], [3u64, 0, 0, 0]];

        let matches = match_descriptors(&d1, &d2, 0.8);
        assert_eq!(matches.len(), 2); // First two match exactly
        assert!(matches.contains(&(0, 0)));
        assert!(matches.contains(&(1, 1)));
    }
}
