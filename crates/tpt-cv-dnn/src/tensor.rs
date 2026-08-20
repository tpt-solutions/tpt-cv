// SPDX-License-Identifier: MIT OR Apache-2.0

//! N-dimensional tensors with C-contiguous (row-major) storage.
//!
//! The runtime stores all activations as `f32`. This is the dominant ONNX
//! data type for inference and keeps the operator kernels simple and
//! numerically predictable. The [`Tensor::dtype`] tag records the original
//! ONNX element type so models that carry `INT64`/quantized metadata can be
//! parsed and round-tripped even though math runs in `f32`.

use crate::error::{DnnError, Result};
use alloc::vec::Vec;

/// The element types the parser understands. Only `Float` participates in math.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    /// 32-bit floating point. The only type that participates in math.
    Float,
    /// 64-bit floating point.
    Double,
    /// Signed 8-bit integer.
    Int8,
    /// Signed 16-bit integer.
    Int16,
    /// Signed 32-bit integer.
    Int32,
    /// Signed 64-bit integer.
    Int64,
    /// Unsigned 8-bit integer.
    Uint8,
    /// Boolean.
    Bool,
    /// IEEE 16-bit floating point.
    Float16,
    /// Brain floating point, 16-bit.
    BFloat16,
}

impl DataType {
    /// Decode an ONNX `TensorProto.DataType` integer (the `onnx` enum value).
    pub fn from_onnx(v: i32) -> Result<DataType> {
        Ok(match v {
            1 => DataType::Float,
            11 => DataType::Double,
            3 => DataType::Int8,
            5 => DataType::Int16,
            6 => DataType::Int32,
            7 => DataType::Int64,
            2 => DataType::Uint8,
            9 => DataType::Bool,
            10 => DataType::Float16,
            16 => DataType::BFloat16,
            _other => return Err(DnnError::Unsupported("tensor data type")),
        })
    }

    /// The ONNX enum value for this type.
    pub fn to_onnx(&self) -> i32 {
        match self {
            DataType::Float => 1,
            DataType::Double => 11,
            DataType::Int8 => 3,
            DataType::Int16 => 5,
            DataType::Int32 => 6,
            DataType::Int64 => 7,
            DataType::Uint8 => 2,
            DataType::Bool => 9,
            DataType::Float16 => 10,
            DataType::BFloat16 => 16,
        }
    }

    /// Number of bytes per element in the serialized ONNX `raw_data` form.
    pub fn elem_bytes(&self) -> usize {
        match self {
            DataType::Float | DataType::Int32 | DataType::Uint8 | DataType::Int8 => 4,
            DataType::Double | DataType::Int64 => 8,
            DataType::Int16 | DataType::Float16 | DataType::BFloat16 => 2,
            DataType::Bool => 1,
        }
    }
}

/// A dense, C-contiguous `f32` tensor with an explicit shape and element type.
///
/// Strides are stored but the buffer is always row-major packed, so
/// `strides[i] == product(shape[i+1..])`. Layout conversions (NCHW/NHWC) and
/// transposes produce new packed tensors.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    dtype: DataType,
    shape: Vec<usize>,
    strides: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    /// Create an uninitialized (zeroed) tensor of `shape`.
    pub fn new(dtype: DataType, shape: &[usize]) -> Self {
        let len: usize = shape.iter().product();
        Tensor {
            dtype,
            shape: shape.to_vec(),
            strides: Self::contiguous_strides(shape),
            data: alloc::vec![0.0; len],
        }
    }

    /// Create a tensor from existing `f32` data and a shape. The data length
    /// must equal the product of the shape dimensions.
    pub fn from_data(dtype: DataType, shape: &[usize], data: Vec<f32>) -> Result<Self> {
        let len: usize = shape.iter().product();
        if data.len() != len {
            return Err(DnnError::ShapeMismatch("tensor data/shape length"));
        }
        Ok(Tensor {
            dtype,
            shape: shape.to_vec(),
            strides: Self::contiguous_strides(shape),
            data,
        })
    }

    /// A scalar (rank-0) tensor.
    pub fn scalar(v: f32) -> Self {
        Tensor {
            dtype: DataType::Float,
            shape: alloc::vec![],
            strides: alloc::vec![],
            data: alloc::vec![v],
        }
    }

    fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = alloc::vec![0usize; shape.len()];
        let mut s = 1usize;
        for i in (0..shape.len()).rev() {
            strides[i] = s;
            s = s.saturating_mul(shape[i]);
        }
        strides
    }

    /// The element type tag (records the original ONNX type).
    #[inline]
    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    /// The tensor shape.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The tensor strides (always C-contiguous here).
    #[inline]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Number of elements (product of shape).
    #[inline]
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// Tensor rank.
    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The backing `f32` buffer.
    #[inline]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// The mutable backing `f32` buffer.
    #[inline]
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Total number of bytes in the backing buffer.
    #[inline]
    pub fn nbytes(&self) -> usize {
        self.data.len() * core::mem::size_of::<f32>()
    }

    /// Linear offset into `data` for a multi-index.
    pub fn offset(&self, index: &[usize]) -> usize {
        let mut off = 0usize;
        for i in 0..self.shape.len() {
            off += index.get(i).copied().unwrap_or(0) * self.strides[i];
        }
        off
    }

    /// Read the element at `index` (panics on out-of-bounds index length).
    #[inline]
    pub fn get(&self, index: &[usize]) -> f32 {
        self.data[self.offset(index)]
    }

    /// Write the element at `index`.
    #[inline]
    pub fn set(&mut self, index: &[usize], v: f32) {
        let off = self.offset(index);
        self.data[off] = v;
    }

    /// Reshape to `new_shape`, which may contain at most one `-1` (inferred)
    /// dimension. Returns an error if the product disagrees with the element
    /// count. The data is reused as-is (C-contiguous assumption).
    pub fn reshape(&self, new_shape: &[isize]) -> Result<Tensor> {
        let total = self.numel();
        let neg_count = new_shape.iter().filter(|d| **d < 0).count();
        if neg_count > 1 {
            return Err(DnnError::ShapeMismatch("reshape: multiple -1 dims"));
        }
        let mut inferred = 0usize;
        if neg_count == 1 {
            let known: usize = new_shape
                .iter()
                .filter_map(|d| if *d >= 0 { Some(*d as usize) } else { None })
                .product();
            if known == 0 {
                return Err(DnnError::ShapeMismatch("reshape: divide by zero"));
            }
            inferred = total / known;
        }
        let shape: Vec<usize> = new_shape
            .iter()
            .map(|d| if *d < 0 { inferred } else { *d as usize })
            .collect();
        if shape.iter().product::<usize>() != total {
            return Err(DnnError::ShapeMismatch("reshape: element count mismatch"));
        }
        Ok(Tensor {
            dtype: self.dtype,
            strides: Self::contiguous_strides(&shape),
            shape,
            data: self.data.clone(),
        })
    }

    /// Transpose the tensor using `perm` (must be a permutation of `0..rank`).
    pub fn transpose(&self, perm: &[usize]) -> Result<Tensor> {
        if perm.len() != self.rank() {
            return Err(DnnError::ShapeMismatch("transpose: bad permutation length"));
        }
        let mut seen = alloc::vec![false; self.rank()];
        for &p in perm {
            if p >= self.rank() || seen[p] {
                return Err(DnnError::ShapeMismatch("transpose: invalid permutation"));
            }
            seen[p] = true;
        }
        let new_shape: Vec<usize> = perm.iter().map(|&p| self.shape[p]).collect();
        let mut out = Tensor::new(self.dtype, &new_shape);
        let rank = self.rank();
        let mut idx = alloc::vec![0usize; rank];
        let mut out_idx = alloc::vec![0usize; rank];
        // Iterate over all elements.
        let total = self.numel();
        for flat in 0..total {
            // Decode flat index in source C-order (most-significant dim first).
            let mut rem = flat;
            for i in (0..rank).rev() {
                idx[i] = rem % self.shape[i];
                rem /= self.shape[i];
            }
            for (i, slot) in out_idx.iter_mut().enumerate() {
                *slot = idx[perm[i]];
            }
            let mut out_off = 0usize;
            for (i, &v) in out_idx.iter().enumerate() {
                out_off += v * out.strides[i];
            }
            out.data[out_off] = self.data[flat];
        }
        Ok(out)
    }

    /// Returns true if the tensor is laid out as NCHW (rank 4).
    pub fn is_nchw(&self) -> bool {
        self.rank() == 4
    }

    /// Convert an NCHW tensor to NHWC (rank must be 4).
    pub fn to_nhwc(&self) -> Result<Tensor> {
        if self.rank() != 4 {
            return Err(DnnError::ShapeMismatch("to_nhwc: expected rank 4"));
        }
        let perm = [0, 2, 3, 1];
        self.transpose(&perm)
    }

    /// Convert an NHWC tensor to NCHW (rank must be 4).
    pub fn to_nchw(&self) -> Result<Tensor> {
        if self.rank() != 4 {
            return Err(DnnError::ShapeMismatch("to_nchw: expected rank 4"));
        }
        let perm = [0, 3, 1, 2];
        self.transpose(&perm)
    }

    /// Maximum absolute difference against another tensor (for parity tests).
    pub fn max_abs_diff(&self, other: &Tensor) -> f32 {
        if self.data.len() != other.data.len() {
            return f32::INFINITY;
        }
        let mut m = 0.0f32;
        for i in 0..self.data.len() {
            let d = (self.data[i] - other.data[i]).abs();
            if d > m {
                m = d;
            }
        }
        m
    }
}
