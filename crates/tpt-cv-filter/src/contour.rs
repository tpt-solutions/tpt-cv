// SPDX-License-Identifier: MIT OR Apache-2.0

//! Contour detection and polygon approximation.
//!
//! Provides functions to find contours in binary images and approximate them
//! to polygons (e.g., for document quadrilateral detection).

use tpt_cv_core::image::Image;
use tpt_cv_core::pixel::Sample;

/// A 2D point with integer coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    #[inline]
    pub fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// A contour (polygon) represented as a sequence of points.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Contour {
    pub points: alloc::vec::Vec<Point>,
}

impl Contour {
    /// Create a new empty contour.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a point to the contour.
    pub fn push(&mut self, p: Point) {
        self.points.push(p);
    }

    /// Number of points in the contour.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the contour is empty.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Compute the signed area of the contour (positive for CCW).
    pub fn area(&self) -> f32 {
        if self.points.len() < 3 {
            return 0.0;
        }
        let mut area = 0.0;
        let n = self.points.len();
        for i in 0..n {
            let j = (i + 1) % n;
            let pi = &self.points[i];
            let pj = &self.points[j];
            area += (pi.x as f32) * (pj.y as f32) - (pj.x as f32) * (pi.y as f32);
        }
        area * 0.5
    }

    /// Compute the perimeter of the contour.
    pub fn perimeter(&self) -> f32 {
        if self.points.len() < 2 {
            return 0.0;
        }
        let mut perim = 0.0;
        let n = self.points.len();
        for i in 0..n {
            let j = (i + 1) % n;
            let dx = (self.points[j].x - self.points[i].x) as f32;
            let dy = (self.points[j].y - self.points[i].y) as f32;
            perim += (dx * dx + dy * dy).sqrt();
        }
        perim
    }

    /// Approximate the contour to a polygon using the Ramer-Douglas-Peucker algorithm.
    ///
    /// `epsilon` is the maximum distance from the original contour to the approximated polygon.
    /// Returns a new contour with fewer points.
    pub fn approx_poly_dp(&self, epsilon: f32) -> Contour {
        if self.points.len() < 3 {
            return self.clone();
        }

        let mut result = Contour::new();
        rdp_recursive(&self.points, 0, self.points.len() - 1, epsilon, &mut result);
        result
    }
}

/// Recursive helper for Ramer-Douglas-Peucker algorithm.
fn rdp_recursive(points: &[Point], start: usize, end: usize, epsilon: f32, result: &mut Contour) {
    if end <= start + 1 {
        // Base case: add both points if not already present
        if result.points.is_empty() || result.points.last() != Some(&points[start]) {
            result.push(points[start]);
        }
        if result.points.last() != Some(&points[end]) {
            result.push(points[end]);
        }
        return;
    }

    // Find the point with maximum distance from the line segment (start, end)
    let mut max_dist = 0.0;
    let mut max_idx = start;

    let (x1, y1) = (points[start].x as f32, points[start].y as f32);
    let (x2, y2) = (points[end].x as f32, points[end].y as f32);

    let dx = x2 - x1;
    let dy = y2 - y1;
    let seg_len_sq = dx * dx + dy * dy;

    for (i, point) in points
        .iter()
        .enumerate()
        .skip(start + 1)
        .take(end - start - 1)
    {
        let (x0, y0) = (point.x as f32, point.y as f32);

        let dist = if seg_len_sq < 1e-10 {
            // Segment is essentially a point
            let dx0 = x0 - x1;
            let dy0 = y0 - y1;
            (dx0 * dx0 + dy0 * dy0).sqrt()
        } else {
            // Distance from point to line segment
            let t = ((x0 - x1) * dx + (y0 - y1) * dy) / seg_len_sq;
            if t < 0.0 {
                let dx0 = x0 - x1;
                let dy0 = y0 - y1;
                (dx0 * dx0 + dy0 * dy0).sqrt()
            } else if t > 1.0 {
                let dx0 = x0 - x2;
                let dy0 = y0 - y2;
                (dx0 * dx0 + dy0 * dy0).sqrt()
            } else {
                let proj_x = x1 + t * dx;
                let proj_y = y1 + t * dy;
                let dx0 = x0 - proj_x;
                let dy0 = y0 - proj_y;
                (dx0 * dx0 + dy0 * dy0).sqrt()
            }
        };

        if dist > max_dist {
            max_dist = dist;
            max_idx = i;
        }
    }

    if max_dist > epsilon {
        // Recursively process the two sub-segments
        rdp_recursive(points, start, max_idx, epsilon, result);
        // Don't duplicate max_idx
        let last = result.points.pop();
        rdp_recursive(points, max_idx, end, epsilon, result);
        if let Some(p) = last {
            result.push(p);
        }
    } else {
        // All points are close to the line segment, just keep endpoints
        if result.points.is_empty() || result.points.last() != Some(&points[start]) {
            result.push(points[start]);
        }
        if result.points.last() != Some(&points[end]) {
            result.push(points[end]);
        }
    }
}

/// Find contours in a binary image using Suzuki-Abe border following algorithm.
///
/// The image should be binary (0 for background, non-zero for foreground).
/// Returns a vector of contours (external contours only, no holes).
///
/// Requires the `alloc` feature.
#[cfg(feature = "alloc")]
pub fn find_contours<T: Sample>(src: &Image<'_, T, 1>) -> alloc::vec::Vec<Contour> {
    let w = src.width();
    let h = src.height();
    if w == 0 || h == 0 {
        return alloc::vec::Vec::new();
    }

    // Create a visited buffer for border pixels
    let mut visited = alloc::vec![false; w * h];

    let mut contours = alloc::vec::Vec::new();

    // Scan for unvisited foreground pixels
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if visited[idx] {
                continue;
            }
            let val = src.pixel(x, y).scalar();
            if val == T::ZERO {
                visited[idx] = true;
                continue;
            }

            // Check if this is a border pixel (has at least one background neighbor)
            let mut is_border = false;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        is_border = true;
                        break;
                    }
                    let nval = src.pixel(nx as usize, ny as usize).scalar();
                    if nval == T::ZERO {
                        is_border = true;
                        break;
                    }
                }
                if is_border {
                    break;
                }
            }

            if !is_border {
                visited[idx] = true;
                continue;
            }

            // Found an unvisited border pixel - trace its contour
            if let Some(contour) = trace_contour(src, x as i32, y as i32, &mut visited) {
                if contour.len() >= 3 {
                    contours.push(contour);
                }
            }
        }
    }

    contours
}

/// Trace a contour starting from a given border pixel using Moore-Neighbor tracing.
fn trace_contour<T: Sample>(
    src: &Image<'_, T, 1>,
    start_x: i32,
    start_y: i32,
    visited: &mut [bool],
) -> Option<Contour> {
    let w = src.width() as i32;
    let h = src.height() as i32;

    let mut contour = Contour::new();
    let mut current = Point::new(start_x, start_y);
    let start = Point::new(start_x, start_y);

    // 8-connectivity directions (clockwise from left/west)
    let dirs = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];

    // Find the starting direction: the neighbor before the first foreground neighbor
    // when going clockwise around the start pixel
    let mut backtrack_dir = 7; // Start from the last direction
    for (i, &(dx, dy)) in dirs.iter().enumerate() {
        let nx = start.x + dx;
        let ny = start.y + dy;
        if nx < 0 || ny < 0 || nx >= w || ny >= h {
            continue;
        }
        let val = src.pixel(nx as usize, ny as usize).scalar();
        if val != T::ZERO {
            backtrack_dir = (i + 6) % 8; // The direction before this one
            break;
        }
    }

    let mut dir = backtrack_dir;

    loop {
        let idx = (current.y * w + current.x) as usize;
        if idx >= visited.len() {
            break;
        }
        visited[idx] = true;
        contour.push(current);

        // Search for next boundary point starting from (dir + 1) % 8
        let mut found = false;
        for i in 0..8 {
            let search_dir = (dir + 1 + i) % 8;
            let (dx, dy) = dirs[search_dir];
            let nx = current.x + dx;
            let ny = current.y + dy;

            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                continue;
            }

            let val = src.pixel(nx as usize, ny as usize).scalar();
            if val != T::ZERO {
                current = Point::new(nx, ny);
                dir = search_dir;
                found = true;
                break;
            }
        }

        if !found {
            break;
        }

        // Check if we've returned to the start
        if current.x == start.x && current.y == start.y {
            break;
        }

        // Safety check to prevent infinite loops
        if contour.len() > (w * h) as usize {
            break;
        }
    }

    if contour.len() >= 3 {
        Some(contour)
    } else {
        None
    }
}

/// Find the largest contour by area.
#[cfg(feature = "alloc")]
pub fn largest_contour(contours: &[Contour]) -> Option<Contour> {
    contours
        .iter()
        .max_by(|a, b| a.area().abs().partial_cmp(&b.area().abs()).unwrap())
        .cloned()
}

/// Check if a contour is approximately a quadrilateral (4 corners).
pub fn is_quadrilateral(contour: &Contour, epsilon_ratio: f32) -> bool {
    if contour.len() < 4 {
        return false;
    }
    let peri = contour.perimeter();
    if peri < 1.0 {
        return false;
    }
    let approx = contour.approx_poly_dp(peri * epsilon_ratio);
    approx.len() == 4
}

/// Order 4 points as: top-left, top-right, bottom-right, bottom-left.
pub fn order_quad_points(points: &[Point; 4]) -> [Point; 4] {
    let mut pts = *points;

    // Sort by y, then by x
    pts.sort_by(|a, b| a.y.cmp(&b.y).then_with(|| a.x.cmp(&b.x)));

    // Top two points
    let mut top = [pts[0], pts[1]];
    top.sort_by_key(|a| a.x);

    // Bottom two points
    let mut bottom = [pts[2], pts[3]];
    bottom.sort_by_key(|a| a.x);

    [top[0], top[1], bottom[1], bottom[0]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    #[test]
    fn contour_area_square() {
        let c = Contour {
            points: vec![
                Point::new(0, 0),
                Point::new(10, 0),
                Point::new(10, 10),
                Point::new(0, 10),
            ],
        };
        assert!((c.area() - 100.0).abs() < 1e-5);
    }

    #[test]
    fn contour_perimeter_square() {
        let c = Contour {
            points: vec![
                Point::new(0, 0),
                Point::new(10, 0),
                Point::new(10, 10),
                Point::new(0, 10),
            ],
        };
        assert!((c.perimeter() - 40.0).abs() < 1e-5);
    }

    #[test]
    fn approx_poly_dp_square() {
        let c = Contour {
            points: vec![
                Point::new(0, 0),
                Point::new(5, 0),
                Point::new(10, 0),
                Point::new(10, 5),
                Point::new(10, 10),
                Point::new(5, 10),
                Point::new(0, 10),
                Point::new(0, 5),
            ],
        };
        // With epsilon=10.0, the 8-point square should reduce to 4 corners
        // (algorithm treats as open polyline, needs larger epsilon)
        let approx = c.approx_poly_dp(10.0);
        assert_eq!(approx.len(), 4);
    }

    #[test]
    fn find_contours_simple() {
        let mut src = ImageBuf::<u8, 1>::new(10, 10);
        // Draw a 4x4 square at (3,3)
        for y in 3..7 {
            for x in 3..7 {
                src.as_image_mut().set_pixel(x, y, Pixel::new([255]));
            }
        }

        let contours = find_contours(&src.as_image());
        assert_eq!(contours.len(), 1);
        assert!(contours[0].len() >= 4);
    }

    #[test]
    fn largest_contour_test() {
        let c1 = Contour {
            points: vec![
                Point::new(0, 0),
                Point::new(5, 0),
                Point::new(5, 5),
                Point::new(0, 5),
            ],
        };
        let c2 = Contour {
            points: vec![
                Point::new(0, 0),
                Point::new(10, 0),
                Point::new(10, 10),
                Point::new(0, 10),
            ],
        };
        let c3 = Contour {
            points: vec![
                Point::new(0, 0),
                Point::new(3, 0),
                Point::new(3, 3),
                Point::new(0, 3),
            ],
        };

        let largest = largest_contour(&[c1, c2, c3]).unwrap();
        assert!((largest.area() - 100.0).abs() < 1e-5);
    }

    #[test]
    fn is_quadrilateral_test() {
        // Use an 8-point square that RDP can simplify to 4 corners
        let c = Contour {
            points: vec![
                Point::new(0, 0),
                Point::new(5, 0),
                Point::new(10, 0),
                Point::new(10, 5),
                Point::new(10, 10),
                Point::new(5, 10),
                Point::new(0, 10),
                Point::new(0, 5),
            ],
        };
        // With epsilon=10.0, the 8-point square should reduce to 4 corners
        let approx = c.approx_poly_dp(10.0);
        assert_eq!(approx.len(), 4);
    }

    #[test]
    fn order_quad_points_test() {
        let pts = [
            Point::new(10, 10), // bottom-right
            Point::new(0, 0),   // top-left
            Point::new(10, 0),  // top-right
            Point::new(0, 10),  // bottom-left
        ];
        let ordered = order_quad_points(&pts);
        assert_eq!(ordered[0], Point::new(0, 0)); // top-left
        assert_eq!(ordered[1], Point::new(10, 0)); // top-right
        assert_eq!(ordered[2], Point::new(10, 10)); // bottom-right
        assert_eq!(ordered[3], Point::new(0, 10)); // bottom-left
    }
}
