// SPDX-License-Identifier: MIT OR Apache-2.0

//! `frame-source` — a `no_std`-safe streaming [`FrameSource`] abstraction.
//!
//! This is a *demo-layer* crate (not part of the five published `tpt-cv`
//! crates) that unifies the frame ingestion paths of the demos behind one
//! pluggable trait:
//!
//! - `document-scanner-wasm` pulls frames from the browser camera pipeline
//!   (`getUserMedia` → canvas grab);
//! - `defect-inspector` synthesizes a simulated camera feed;
//! - future backends (async serial/USB cameras) can implement the same trait
//!   without touching the vision pipelines or violating the core no-FFI rule.
//!
//! The trait is generic over the frame payload, so this crate has **zero
//! dependencies** — it does not even depend on `tpt-cv-core` — and builds
//! for `no_std` targets unchanged.
//!
//! # Example
//!
//! ```
//! use frame_source::{FrameSource, FromIterator};
//!
//! let mut src = FromIterator::new(vec![1u8, 2, 3].into_iter());
//! assert_eq!(src.next_frame(), Some(1));
//! assert_eq!(src.size_hint(), Some(2));
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]

/// A push- or pull-style source of consecutive frames.
///
/// Implementors produce frames of an associated type ([`FrameSource::Frame`])
/// until exhausted; returning `None` signals end-of-stream exactly like
/// [`core::iter::Iterator`]. Keeping the trait generic over the payload lets
/// each demo feed its native representation (RGBA byte slices in WASM,
/// grayscale buffers on the host) through the same abstraction.
pub trait FrameSource {
    /// The per-frame payload produced by this source.
    type Frame;

    /// Produce the next frame, or `None` when the stream has ended.
    fn next_frame(&mut self) -> Option<Self::Frame>;

    /// Lower bound on remaining frames; `None` means unknown/unbounded
    /// (live sources such as a camera). Defaults to `None`.
    fn size_hint(&self) -> Option<usize> {
        None
    }
}

/// Adapt any [`core::iter::Iterator`] into a [`FrameSource`].
#[derive(Debug, Clone)]
pub struct FromIterator<I> {
    iter: I,
}

impl<I> FromIterator<I> {
    /// Wrap an iterator as a frame source.
    pub fn new(iter: I) -> Self {
        Self { iter }
    }
}

impl<I: Iterator> FrameSource for FromIterator<I> {
    type Frame = I::Item;

    fn next_frame(&mut self) -> Option<Self::Frame> {
        self.iter.next()
    }

    fn size_hint(&self) -> Option<usize> {
        let (_, upper) = self.iter.size_hint();
        upper
    }
}

/// A frame source driven by a closure — the bridge between callback-style
/// platform APIs (e.g. `requestAnimationFrame` / `getUserMedia` on the web)
/// and pull-style pipelines.
pub struct FromFn<F> {
    f: F,
}

impl<T, F: FnMut() -> Option<T>> FromFn<F> {
    /// Wrap a `FnMut() -> Option<T>` closure as a frame source.
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<T, F: FnMut() -> Option<T>> FrameSource for FromFn<F> {
    type Frame = T;

    fn next_frame(&mut self) -> Option<Self::Frame> {
        (self.f)()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iterator_adapter_yields_all_frames() {
        let mut src = FromIterator::new(0..3);
        assert_eq!(src.size_hint(), Some(3));
        assert_eq!(src.next_frame(), Some(0));
        assert_eq!(src.next_frame(), Some(1));
        assert_eq!(src.next_frame(), Some(2));
        assert_eq!(src.next_frame(), None);
        assert_eq!(src.size_hint(), Some(0));
    }

    #[test]
    fn closure_adapter_drives_stream_end() {
        let mut count = 0u32;
        let mut src = FromFn::new(move || {
            count += 1;
            if count <= 2 {
                Some(count)
            } else {
                None
            }
        });
        assert_eq!(src.next_frame(), Some(1));
        assert_eq!(src.next_frame(), Some(2));
        assert_eq!(src.next_frame(), None);
    }

    #[test]
    fn custom_source_reports_hint() {
        struct Fixed {
            remaining: usize,
        }
        impl FrameSource for Fixed {
            type Frame = u8;
            fn next_frame(&mut self) -> Option<u8> {
                self.remaining = self.remaining.checked_sub(1)?;
                Some(7)
            }
            fn size_hint(&self) -> Option<usize> {
                Some(self.remaining)
            }
        }
        let mut s = Fixed { remaining: 2 };
        assert_eq!(s.size_hint(), Some(2));
        assert_eq!(s.next_frame(), Some(7));
        assert_eq!(s.size_hint(), Some(1));
        assert_eq!(s.next_frame(), Some(7));
        assert_eq!(s.next_frame(), None);
    }
}
