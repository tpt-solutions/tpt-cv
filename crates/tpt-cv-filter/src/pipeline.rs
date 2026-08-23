// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative grayscale filter pipeline with automatic scratch-buffer reuse.
//!
//! Stages are declared once as data ([`Stage`]) and executed by a
//! [`PipelineRunner`] that owns its intermediate buffers. Re-running the same
//! pipeline on new frames performs no per-frame allocation after the first
//! call, which formalizes the hand-rolled pattern used by the demos
//! (grayscale → blur → edge → morphology chains).

use crate::conv::{gaussian_blur, Border};
use crate::edge::canny;
use crate::median::median_filter;
use crate::morphology::{close, dilate, erode, open, Kernel};

use tpt_cv_core::image::{Image, ImageBuf, ImageMut};
use tpt_cv_core::pixel::Sample;

/// One declared pipeline stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stage {
    /// Gaussian blur (`sigma`, kernel radius).
    Blur(f32, usize),
    /// Canny edge detection (low, high, sigma).
    Canny(f32, f32, f32),
    /// Median filter (square side radius).
    Median(usize),
    /// Erode with a structuring element.
    Erode(Kernel),
    /// Dilate with a structuring element.
    Dilate(Kernel),
    /// Morphological opening with a structuring element.
    Open(Kernel),
    /// Morphological closing with a structuring element.
    Close(Kernel),
}

/// A declared sequence of grayscale stages. Build with the chainable methods,
/// then execute via [`Pipeline::runner`] or [`Pipeline::run`].
///
/// # Example
///
/// ```
/// use tpt_cv_core::image::ImageBuf;
/// use tpt_cv_core::pixel::Pixel;
/// use tpt_cv_filter::pipeline::Pipeline;
///
/// let mut frame = ImageBuf::<u8, 1>::new(64, 64);
/// for y in 0..64 {
///     for x in 0..64 {
///         frame.as_image_mut()
///             .set_pixel(x, y, Pixel::new([(((x * 4) ^ (y * 4)) & 255) as u8]));
///     }
/// }
///
/// let mut runner = Pipeline::new().blur(1.0, 2).canny(40.0, 120.0, 1.0).runner();
/// let mut out = ImageBuf::<u8, 1>::new(64, 64);
/// assert!(runner.run(&frame.as_image(), &mut out.as_image_mut()));
///
/// // Re-running reuses the runner's internal buffers — no new allocations.
/// assert!(runner.run(&frame.as_image(), &mut out.as_image_mut()));
/// ```
#[derive(Clone, Debug, Default)]
pub struct Pipeline {
    stages: alloc::vec::Vec<Stage>,
}

impl Pipeline {
    /// Create an empty pipeline (identity transform).
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a Gaussian blur stage.
    pub fn blur(mut self, sigma: f32, radius: usize) -> Self {
        self.stages.push(Stage::Blur(sigma, radius));
        self
    }

    /// Append a Canny edge stage.
    pub fn canny(mut self, low: f32, high: f32, sigma: f32) -> Self {
        self.stages.push(Stage::Canny(low, high, sigma));
        self
    }

    /// Append a median filter stage.
    pub fn median(mut self, radius: usize) -> Self {
        self.stages.push(Stage::Median(radius));
        self
    }

    /// Append an erode stage.
    pub fn erode(mut self, kernel: Kernel) -> Self {
        self.stages.push(Stage::Erode(kernel));
        self
    }

    /// Append a dilate stage.
    pub fn dilate(mut self, kernel: Kernel) -> Self {
        self.stages.push(Stage::Dilate(kernel));
        self
    }

    /// Append a morphological open stage.
    pub fn open(mut self, kernel: Kernel) -> Self {
        self.stages.push(Stage::Open(kernel));
        self
    }

    /// Append a morphological close stage.
    pub fn close(mut self, kernel: Kernel) -> Self {
        self.stages.push(Stage::Close(kernel));
        self
    }

    /// Execute the pipeline, allocating fresh scratch buffers. For repeated
    /// frames prefer [`Pipeline::runner`].
    pub fn run<T: Sample>(&self, src: &Image<'_, T, 1>, dst: &mut ImageMut<'_, u8, 1>) -> bool {
        let mut runner = self.runner();
        runner.run(src, dst)
    }

    /// Build a [`PipelineRunner`] that reuses its scratch buffers across
    /// frames.
    pub fn runner(&self) -> PipelineRunner {
        PipelineRunner {
            pipeline: self.clone(),
            a: None,
            b: None,
            scratch: None,
        }
    }

    /// The declared stages, in execution order.
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }
}

/// Executing owner of a [`Pipeline`]'s scratch buffers. Buffers grow to the
/// incoming frame size on first use and are reused verbatim afterwards.
pub struct PipelineRunner {
    pipeline: Pipeline,
    a: Option<ImageBuf<u8, 1>>,
    b: Option<ImageBuf<u8, 1>>,
    scratch: Option<ImageBuf<u8, 1>>,
}

impl PipelineRunner {
    /// Ensure all three internal buffers are exactly `w × h`.
    fn ensure(&mut self, w: usize, h: usize) {
        for buf in [&mut self.a, &mut self.b, &mut self.scratch] {
            match buf {
                Some(b) if b.as_image().width() == w && b.as_image().height() == h => {}
                _ => *buf = Some(ImageBuf::<u8, 1>::new(w, h)),
            }
        }
    }

    /// Run the pipeline on one frame. Returns `false` if any stage rejects
    /// the input (size mismatch or invalid parameters).
    pub fn run<T: Sample>(&mut self, src: &Image<'_, T, 1>, dst: &mut ImageMut<'_, u8, 1>) -> bool {
        if src.width() != dst.width() || src.height() != dst.height() {
            return false;
        }
        let (w, h) = (src.width(), src.height());
        if self.pipeline.stages.is_empty() {
            for y in 0..h {
                let srow = src.row(y);
                let drow = dst.row_mut(y);
                for x in 0..w {
                    drow[x] = srow[x].as_f32() as u8;
                }
            }
            return true;
        }

        self.ensure(w, h);

        // Copy the source frame into buffer A (the first ping-pong half).
        {
            let mut a = self.a.as_mut().unwrap().as_image_mut();
            for y in 0..h {
                let srow = src.row(y);
                let drow = a.row_mut(y);

                for x in 0..w {
                    drow[x] = srow[x].as_f32() as u8;
                }
            }
        }

        // Ping-pong stages between A and B; the final stage writes straight
        // into the caller's destination.
        let n = self.pipeline.stages.len();
        let mut cur_is_a = true;
        for (i, stage) in self.pipeline.stages.iter().enumerate() {
            let last = i == n - 1;
            let ok = if cur_is_a {
                let cur = self.a.as_ref().unwrap().as_image();
                if last {
                    apply_stage(stage, &cur, dst, self.scratch.as_mut())
                } else {
                    let mut nxt = self.b.as_mut().unwrap().as_image_mut();
                    apply_stage(stage, &cur, &mut nxt, self.scratch.as_mut())
                }
            } else {
                let cur = self.b.as_ref().unwrap().as_image();
                if last {
                    apply_stage(stage, &cur, dst, self.scratch.as_mut())
                } else {
                    let mut nxt = self.a.as_mut().unwrap().as_image_mut();
                    apply_stage(stage, &cur, &mut nxt, self.scratch.as_mut())
                }
            };

            if !ok {
                return false;
            }
            cur_is_a = !cur_is_a;
        }
        true
    }
}

fn apply_stage(
    stage: &Stage,
    src: &Image<'_, u8, 1>,
    dst: &mut ImageMut<'_, u8, 1>,
    scratch: Option<&mut ImageBuf<u8, 1>>,
) -> bool {
    match *stage {
        Stage::Blur(sigma, radius) => gaussian_blur(src, sigma, radius, dst, Border::Replicate),
        Stage::Canny(low, high, sigma) => canny(src, low, high, sigma, dst),
        Stage::Median(r) => median_filter(src, r, dst),
        Stage::Erode(k) => erode(src, k, dst),
        Stage::Dilate(k) => dilate(src, k, dst),
        // open/close need their own scratch buffer, distinct from src and dst.
        Stage::Open(k) => match scratch {
            Some(s) => open(src, k, &mut s.as_image_mut(), dst),
            None => false,
        },
        Stage::Close(k) => match scratch {
            Some(s) => close(src, k, &mut s.as_image_mut(), dst),
            None => false,
        },
    }
}
