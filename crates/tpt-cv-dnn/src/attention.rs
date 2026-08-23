// SPDX-License-Identifier: MIT OR Apache-2.0

//! Transformer attention primitives built from the runtime's own kernels.
//!
//! These helpers compose the CPU kernels (`MatMul`-style GEMMs, softmax,
//! broadcasting) into scaled dot-product attention and a conventional
//! multi-head attention block, so ViT/DETR-class graphs that decompose
//! attention into primitive ops run with numeric parity against this module
//! as an independent reference.

use crate::error::{DnnError, Result};
use crate::tensor::{validate_shape, DataType, Tensor};
use alloc::vec::Vec;

/// Row-major matrix multiply: `(m, k) @ (k, n) -> (m, n)`.
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = alloc::vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                out[i * n + j] += av * b[p * n + j];
            }
        }
    }
    out
}

/// Split a tensor into its trailing matrix `(rows, cols)` view.
fn as_matrix(t: &Tensor) -> Result<(&[f32], usize, usize)> {
    if t.rank() < 2 {
        return Err(DnnError::ShapeMismatch("attention: expected rank >= 2"));
    }
    let s = t.shape();
    let rows: usize = s[..s.len() - 1].iter().product();
    let cols = s[s.len() - 1];
    validate_shape(&[rows.max(1), cols])?;
    Ok((t.data(), rows, cols))
}

/// Scaled dot-product attention: `softmax(q @ k^T / sqrt(d_k)) @ v`.
///
/// `q`, `k`, `v` are tensors whose leading dimensions form equal-sized batches
/// and whose trailing two dims are the query/key/value matrices
/// (`[..., M, E_k]`, `[..., N, E_k]`, `[..., N, E_v]`). The result has shape
/// `[..., M, E_v]`.
pub fn scaled_dot_product_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (qd, qm, qe) = as_matrix(q)?;
    let (kd, km, ke) = as_matrix(k)?;
    let (vd, vm, ve) = as_matrix(v)?;
    if qm == 0 || km == 0 || vm == 0 {
        return Err(DnnError::ShapeMismatch("attention: empty matrices"));
    }
    let batch_q = q.numel() / (qm * qe);
    if k.numel() != batch_q * km * ke || v.numel() != batch_q * vm * ve {
        return Err(DnnError::ShapeMismatch("attention: batch mismatch"));
    }
    if ke != qe || vm != km {
        return Err(DnnError::ShapeMismatch("attention: key dim mismatch"));
    }
    let scale = 1.0 / libm::sqrtf(qe.max(1) as f32);

    let mut out = Tensor::new(DataType::Float, &[batch_q, qm, ve]);
    let mut scores = alloc::vec![0.0f32; qm * km];
    let mut weights = alloc::vec![0.0f32; qm * km];
    let mut ctx = alloc::vec![0.0f32; qm * ve];
    for b in 0..batch_q {
        let qb = &qd[b * qm * qe..][..qm * qe];
        let kb = &kd[b * km * ke..][..km * ke];
        let vb = &vd[b * vm * ve..][..vm * ve];
        // scores = q @ k^T * scale.
        for (s, slot) in scores.iter_mut().enumerate() {
            let (i, j) = (s / km, s % km);
            let mut acc = 0.0f32;
            for p in 0..qe {
                acc += qb[i * qe + p] * kb[j * ke + p];
            }
            *slot = acc * scale;
        }
        // Numerically stable row-wise softmax.
        for i in 0..qm {
            let (sr, wr) = scores[i * km..(i + 1) * km].split_at(km);
            let row = &mut weights[i * km..(i + 1) * km];
            let max = sr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (w, &sv) in row.iter_mut().zip(sr.iter()) {
                let e = libm::expf(sv - max);
                *w = e;
                sum += e;
            }
            for w in row.iter_mut() {
                *w /= sum;
            }
            let _ = wr;
        }
        ctx = matmul(&weights, vb, qm, km, ve);
        out.data_mut()[b * qm * ve..][..qm * ve].copy_from_slice(&ctx);
    }
    Ok(out)
}

/// Multi-head attention over a single sequence.
///
/// Projects `x` (`[seq, d_model]`) through the query/key/value/output weight
/// matrices (each `[d_model, d_model]`, with optional biases), splits the
/// projected features into `heads` heads, applies
/// [`scaled_dot_product_attention`] per head, concatenates, and applies the
/// output projection. Returns `[seq, d_model]`.
#[allow(clippy::too_many_arguments)]
pub fn multi_head_attention(
    x: &Tensor,
    wq: &Tensor,
    bq: Option<&Tensor>,
    wk: &Tensor,
    bk: Option<&Tensor>,
    wv: &Tensor,
    bv: Option<&Tensor>,
    wo: &Tensor,
    bo: Option<&Tensor>,
    heads: usize,
) -> Result<Tensor> {
    if heads == 0
        || x.rank() != 2
        || wq.rank() != 2
        || wk.rank() != 2
        || wv.rank() != 2
        || wo.rank() != 2
    {
        return Err(DnnError::ShapeMismatch(
            "multi_head_attention: bad ranks/head count",
        ));
    }
    let (seq, d_model) = (x.shape()[0], x.shape()[1]);
    for w in [wq, wk, wv, wo] {
        if w.shape() != [d_model, d_model] {
            return Err(DnnError::ShapeMismatch(
                "multi_head_attention: projections must be [d_model, d_model]",
            ));
        }
    }
    if d_model % heads != 0 {
        return Err(DnnError::ShapeMismatch(
            "multi_head_attention: d_model not divisible by heads",
        ));
    }
    let dk = d_model / heads;
    let project = |w: &Tensor, b: Option<&Tensor>| -> Result<Vec<f32>> {
        let mut y = matmul(x.data(), w.data(), seq, d_model, d_model);
        if let Some(b) = b {
            if b.numel() != d_model {
                return Err(DnnError::ShapeMismatch("multi_head_attention: bias size"));
            }
            for (i, slot) in y.iter_mut().enumerate() {
                *slot += b.data()[i % d_model];
            }
        }
        Ok(y)
    };
    let q = project(wq, bq)?;
    let k = project(wk, bk)?;
    let v = project(wv, bv)?;

    // Extract head `h` columns of a [seq, d_model] projection as [seq, dk].
    let head = |m: &[f32], h: usize| -> Tensor {
        let mut t = Tensor::new(DataType::Float, &[seq, dk]);
        for i in 0..seq {
            t.data_mut()[i * dk..(i + 1) * dk]
                .copy_from_slice(&m[i * d_model + h * dk..i * d_model + (h + 1) * dk]);
        }
        t
    };

    let mut concat = alloc::vec![0.0f32; seq * d_model];
    for h in 0..heads {
        let ctx = scaled_dot_product_attention(&head(&q, h), &head(&k, h), &head(&v, h))?;
        for i in 0..seq {
            concat[i * d_model + h * dk..i * d_model + (h + 1) * dk]
                .copy_from_slice(&ctx.data()[i * dk..(i + 1) * dk]);
        }
    }

    let mut out = matmul(&concat, wo.data(), seq, d_model, d_model);
    if let Some(b) = bo {
        if b.numel() != d_model {
            return Err(DnnError::ShapeMismatch("multi_head_attention: bias size"));
        }
        for (i, slot) in out.iter_mut().enumerate() {
            *slot += b.data()[i % d_model];
        }
    }
    Tensor::from_data(DataType::Float, &[seq, d_model], out)
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn uniform_keys_average_values() {
        // With identical keys, attention is uniform over positions, so each
        // output row equals the mean of the value rows.
        let q = Tensor::from_data(DataType::Float, &[1, 3], vec![1.0, 0.5, -0.5]).unwrap();
        let k = Tensor::from_data(DataType::Float, &[2, 3], vec![0.7; 6]).unwrap();
        let v = Tensor::from_data(DataType::Float, &[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let out = scaled_dot_product_attention(&q, &k, &v).unwrap();
        assert_eq!(out.shape(), &[1, 1, 2]);
        // Column-wise mean over the two value rows.
        assert!((out.data()[0] - 2.0).abs() < 1e-5);
        assert!((out.data()[1] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn sharp_logits_pick_max_key() {
        let q = Tensor::from_data(DataType::Float, &[1, 1], vec![1000.0]).unwrap();
        let k = Tensor::from_data(DataType::Float, &[2, 1], vec![10.0, -10.0]).unwrap();
        let v = Tensor::from_data(DataType::Float, &[2, 1], vec![5.0, 9.0]).unwrap();
        let out = scaled_dot_product_attention(&q, &k, &v).unwrap();
        assert!((out.data()[0] - 5.0).abs() < 1e-3);
    }

    #[test]
    fn mha_identity_projections_run_multi_head() {
        // Identity output projection; per-head attention mixes value rows.
        let seq = 2usize;
        let d = 4usize;
        let eye = Tensor::from_data(
            DataType::Float,
            &[d, d],
            (0..d * d)
                .map(|i| if i / d == i % d { 1.0 } else { 0.0 })
                .collect(),
        )
        .unwrap();
        let x = Tensor::from_data(
            DataType::Float,
            &[seq, d],
            (0..seq * d).map(|i| i as f32 * 0.25).collect(),
        )
        .unwrap();
        let out =
            multi_head_attention(&x, &eye, None, &eye, None, &eye, None, &eye, None, 2).unwrap();
        assert_eq!(out.shape(), &[seq, d]);
        for v in out.data() {
            assert!(v.is_finite());
        }
    }
}
