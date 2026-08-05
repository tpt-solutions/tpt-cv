// SPDX-License-Identifier: MIT OR Apache-2.0

//! Throughput benchmark: SIMD vs scalar separable convolution.
//!
//! Runs with `cargo bench --bench conv` (or `cargo bench -p tpt-cv-filter`).
//! Dependency-free: measures wall time of repeated passes over a realistic
//! grayscale frame and reports pixels/ms.

use std::hint::black_box;
use std::time::Instant;

use tpt_cv_core::image::ImageBuf;
use tpt_cv_filter::conv::{convolve_separable, Border};
use tpt_cv_filter::simd::{convolve_x_f32_valid, uses_simd};

const W: usize = 1280;
const H: usize = 720;
const REPEAT: u32 = 50;

fn bench_separable() {
    let mut src = ImageBuf::<u8, 1>::with_value(W, H, 128);
    let mut dst = ImageBuf::<u8, 1>::new(W, H);
    let mut scratch = ImageBuf::<f32, 1>::new(W, H);
    let kernel = [0.0625f32, 0.25, 0.375, 0.25, 0.0625];

    let start = Instant::now();
    for _ in 0..REPEAT {
        black_box(convolve_separable(
            &src.as_image(),
            &kernel,
            &mut dst.as_image_mut(),
            &mut scratch.as_image_mut(),
            Border::Replicate,
        ));
        std::mem::swap(&mut src, &mut dst);
    }
    let dt = start.elapsed();
    let pixels = W * H * REPEAT as usize;
    println!(
        "separable {}x{}: {} ms/iter, {:.0} Mpix/s",
        W,
        H,
        dt.as_millis() as f64 / REPEAT as f64,
        pixels as f64 / dt.as_secs_f64() / 1e6
    );
}

fn bench_valid_region() {
    let src: Vec<f32> = (0..W).map(|i| (i % 256) as f32).collect();
    let mut dst = vec![0.0f32; W];
    let kernel = [0.0625f32, 0.25, 0.375, 0.25, 0.0625];
    let runs = REPEAT * 100;

    let start = Instant::now();
    for _ in 0..runs {
        black_box(convolve_x_f32_valid(&src, &kernel, &mut dst).is_some());
    }
    let dt = start.elapsed();
    let samples = W * runs as usize;
    println!(
        "row convolution ({}): {:.1} ns/pixel, {:.0} Mpix/s",
        if uses_simd() { "simd" } else { "scalar" },
        dt.as_nanos() as f64 / samples as f64,
        samples as f64 / dt.as_secs_f64() / 1e6
    );
}

fn main() {
    println!(
        "active path: {}",
        if uses_simd() {
            "portable-simd"
        } else {
            "scalar fallback"
        }
    );
    bench_separable();
    bench_valid_region();
}
