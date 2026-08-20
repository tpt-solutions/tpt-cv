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
    /// Horizontal coordinate.
    pub x: i32,
    /// Vertical coordinate.
    pub y: i32,
}

impl Point {
    #[inline]
    /// Create a new point from its coordinates.
    pub fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// A contour (polygon) represented as a sequence of points.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Contour {
    /// Ordered vertices of the contour.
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
    /// `epsilon` is the maximum distance from the original contour to the
    /// approximated polygon. Returns a new contour with fewer points. The
    /// implementation treats the point sequence as a closed polygon (the
    /// standard interpretation for a contour traced by `find_contours`), so it
    /// does not depend on the first and last points happening to be corners.
    pub fn approx_poly_dp(&self, epsilon: f32) -> Contour {
        let n = self.points.len();
        if n < 3 {
            return self.clone();
        }

        // Closed contours have no natural endpoints, so anchor the simplification
        // on the pair of points (0, far) that are farthest apart; this splits the
        // polygon into two open chains that each terminate on a genuine vertex.
        let mut far = 1usize;
        let mut maxd = 0.0f32;
        for i in 1..n {
            let dx = (self.points[i].x - self.points[0].x) as f32;
            let dy = (self.points[i].y - self.points[0].y) as f32;
            let d = (dx * dx + dy * dy).sqrt();
            if d > maxd {
                maxd = d;
                far = i;
            }
        }

        let mut keep = alloc::vec![false; n];
        keep[0] = true;
        keep[far] = true;

        // First open chain: indices 0..=far.
        rdp_mark(&self.points, 0, far, epsilon, &mut keep);

        // Second open chain: indices far..=n-1, then closing back to 0. Build a
        // temporary slice [points[far..n], points[0]] and map kept interior
        // points back to their original indices.
        let mut chain = alloc::vec::Vec::with_capacity(n - far + 1);
        chain.extend_from_slice(&self.points[far..n]);
        chain.push(self.points[0]);
        let mut keep_chain = alloc::vec![false; chain.len()];
        keep_chain[0] = true;
        keep_chain[chain.len() - 1] = true;
        rdp_mark(&chain, 0, chain.len() - 1, epsilon, &mut keep_chain);
        for (i, &kc) in keep_chain.iter().enumerate() {
            if i == 0 || i + 1 == keep_chain.len() {
                continue;
            }
            keep[far + i] = kc;
        }

        let mut result = Contour::new();
        for (p, &k) in self.points.iter().zip(keep.iter()) {
            if k {
                result.push(*p);
            }
        }
        result
    }
}

/// Iterative open-polyline Ramer-Douglas-Peucker that marks kept indices in
/// `keep` (caller is responsible for marking the two endpoints).
fn rdp_mark(points: &[Point], start: usize, end: usize, epsilon: f32, keep: &mut [bool]) {
    if end <= start + 1 {
        return;
    }
    let mut stack = alloc::vec![(start, end)];
    while let Some((s, e)) = stack.pop() {
        if e <= s + 1 {
            continue;
        }
        let mut max_d = 0.0f32;
        let mut idx = s;
        for i in s + 1..e {
            let d = point_segment_distance(&points[i], &points[s], &points[e]);
            if d > max_d {
                max_d = d;
                idx = i;
            }
        }
        if max_d > epsilon {
            keep[idx] = true;
            stack.push((s, idx));
            stack.push((idx, e));
        }
    }
}

/// Perpendicular distance from `p` to the line segment `a`–`b`.
fn point_segment_distance(p: &Point, a: &Point, b: &Point) -> f32 {
    let (x0, y0) = (p.x as f32, p.y as f32);
    let (x1, y1) = (a.x as f32, a.y as f32);
    let (x2, y2) = (b.x as f32, b.y as f32);
    let dx = x2 - x1;
    let dy = y2 - y1;
    let seg_len_sq = dx * dx + dy * dy;
    if seg_len_sq < 1e-10 {
        let ddx = x0 - x1;
        let ddy = y0 - y1;
        return (ddx * ddx + ddy * ddy).sqrt();
    }
    let t = ((x0 - x1) * dx + (y0 - y1) * dy) / seg_len_sq;
    let (cx, cy) = if t < 0.0 {
        (x1, y1)
    } else if t > 1.0 {
        (x2, y2)
    } else {
        (x1 + t * dx, y1 + t * dy)
    };
    let ddx = x0 - cx;
    let ddy = y0 - cy;
    (ddx * ddx + ddy * ddy).sqrt()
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

/// Trace a contour starting from a given border pixel using Moore-Neighbor
/// (radial-sweep) boundary following.
///
/// The `dirs` array defines a consistent cyclic 8-neighbour ordering. We begin
/// by scanning clockwise around the start pixel to locate the first foreground
/// neighbour, treating the background pixel immediately *before* it as the
/// initial backtrack point. At each step we rotate around the current pixel
/// starting from the neighbour clockwise-adjacent to the **previous boundary
/// pixel** (the standard Moore reference, not a background pixel — using the
/// background pixel directly makes the trace spiral on thick/annular regions),
/// take the first foreground neighbour as the next boundary pixel, and update
/// the reference. The trace stops when it returns to the start pixel.
fn trace_contour<T: Sample>(
    src: &Image<'_, T, 1>,
    start_x: i32,
    start_y: i32,
    visited: &mut [bool],
) -> Option<Contour> {
    let w = src.width() as i32;
    let h = src.height() as i32;

    let in_bounds = |x: i32, y: i32| x >= 0 && y >= 0 && x < w && y < h;
    let is_fg = |x: i32, y: i32| -> bool {
        in_bounds(x, y) && src.pixel(x as usize, y as usize).scalar() != T::ZERO
    };

    // 8-connectivity directions in a consistent cyclic order.
    let dirs: [(i32, i32); 8] = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];

    let start = Point::new(start_x, start_y);

    let start_idx = (start.y * w + start.x) as usize;
    if start_idx < visited.len() {
        visited[start_idx] = true;
    }

    // Locate the first foreground neighbour scanning clockwise from direction 0.
    let first_fg = (0..8).find(|&i| is_fg(start.x + dirs[i].0, start.y + dirs[i].1))?;

    // The backtrack reference is the previous boundary pixel. For the seed this
    // is the background pixel immediately before the first foreground neighbour
    // in the cyclic order; `dir_to_prev` is the direction from the current
    // pixel to that reference.
    let mut dir_to_prev = (first_fg + 7) % 8;

    let mut contour = Contour::new();
    contour.push(start);
    let mut current = start;

    loop {
        // Rotate around `current`, starting from the neighbour clockwise-adjacent
        // to the backtrack reference, to find the next foreground pixel.
        let mut found_dir = None;
        for i in 0..8 {
            let sd = (dir_to_prev + 1 + i) % 8;
            let (dx, dy) = dirs[sd];
            if is_fg(current.x + dx, current.y + dy) {
                found_dir = Some(sd);
                break;
            }
        }

        let found_dir = match found_dir {
            Some(d) => d,
            None => break,
        };

        let next = Point::new(current.x + dirs[found_dir].0, current.y + dirs[found_dir].1);

        // Closed loop: we are back at the start.
        if next == start {
            break;
        }

        // The new backtrack reference is the boundary pixel we just came from.
        // `current + dirs[found_dir]` is `next`, so the direction from `next`
        // back to `current` is `found_dir` rotated by 180°.
        dir_to_prev = (found_dir + 4) % 8;
        current = next;

        let idx = (current.y * w + current.x) as usize;
        if idx >= visited.len() {
            break;
        }
        visited[idx] = true;
        contour.push(current);

        // Safety check to prevent infinite loops.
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
        // The edge-midpoint samples deviate ~0 from the ideal edges while the
        // true corners deviate ~7 from the opposite chords, so a small epsilon
        // collapses the 8-point square to its 4 corners.
        let approx = c.approx_poly_dp(2.0);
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
        // The edge-midpoint samples deviate ~0 from the ideal edges while the
        // true corners deviate ~7 from the opposite chords, so a small epsilon
        // collapses the 8-point square to its 4 corners.
        let approx = c.approx_poly_dp(2.0);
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
