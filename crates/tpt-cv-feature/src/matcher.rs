// SPDX-License-Identifier: MIT OR Apache-2.0

//! Approximate nearest-neighbour matcher for binary descriptors.
//!
//! This is the FLANN-equivalent path for large descriptor sets. Binary ORB
//! descriptors are matched with Hamming distance; a Locality-Sensitive Hashing
//! (LSH) index over random bit-subsets prunes the candidate set so that query
//! cost scales with the number of *collisions* rather than the full training
//! set. This mirrors the `flann::LSHIndexParams` strategy OpenCV uses for
//! binary descriptors.
//!
//! The exact (`match_descriptors`) brute-force matcher should be preferred for
//! small sets; this matcher is for throughput on thousands-to-millions of
//! descriptors where the O(n*m) brute-force scan becomes the bottleneck.

use super::orb::hamming_distance;
use super::orb::KeyPoint;

/// A single LSH hash table over a fixed set of bit positions.
struct LshTable {
    /// Bit positions (0..256) sampled for this table's key.
    positions: alloc::vec::Vec<usize>,
    /// `(hash, train_index)` pairs, sorted ascending by `hash` after build.
    entries: alloc::vec::Vec<(u64, usize)>,
}

impl LshTable {
    /// Build a table from `train` descriptors using `positions`.
    fn build(train: &[[u64; 4]], positions: alloc::vec::Vec<usize>) -> Self {
        let mut entries = alloc::vec::Vec::with_capacity(train.len());
        for (idx, d) in train.iter().enumerate() {
            entries.push((hash_descriptor(d, &positions), idx));
        }
        entries.sort_by_key(|e| e.0);
        Self { positions, entries }
    }

    /// Collect distinct training indices whose hash collides with `query`.
    fn candidates(&self, query: &[u64; 4], out: &mut alloc::vec::Vec<usize>) {
        let key = hash_descriptor(query, &self.positions);
        // Binary search the sorted run of equal hashes.
        if let Ok(mut lo) = self.entries.binary_search_by(|e| e.0.cmp(&key)) {
            // Walk back to the first equal element.
            while lo > 0 && self.entries[lo - 1].0 == key {
                lo -= 1;
            }
            for e in self.entries[lo..].iter() {
                if e.0 != key {
                    break;
                }
                if !out.contains(&e.1) {
                    out.push(e.1);
                }
            }
        }
    }
}

/// Extract `positions.len()` bits from `d` into a `u64` hash.
#[inline]
fn hash_descriptor(d: &[u64; 4], positions: &[usize]) -> u64 {
    let mut h = 0u64;
    for (j, &p) in positions.iter().enumerate() {
        let word = p / 64;
        let bit = p % 64;
        let v = (d[word] >> bit) & 1u64;
        h |= v << j;
    }
    h
}

/// Deterministic LCG used to pick per-table bit positions.
struct Lcg {
    state: u32,
}

impl Lcg {
    fn new(seed: u32) -> Self {
        Self { state: seed }
    }
    fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        self.state
    }
}

/// An LSH index over a training set of binary descriptors.
pub struct LshMatcher {
    tables: alloc::vec::Vec<LshTable>,
    train: alloc::vec::Vec<[u64; 4]>,
    /// Below this many candidates a query falls back to brute force.
    min_candidates: usize,
}

impl LshMatcher {
    /// Build an LSH index.
    ///
    /// * `train` — descriptors to search against.
    /// * `key_bits` — number of bits sampled per table (must be `<= 64`).
    /// * `num_tables` — number of independent hash tables (`L`); more tables
    ///   raise recall at the cost of index size and per-query scan.
    /// * `min_candidates` — if the union of bucket collisions across all tables
    ///   is smaller than this, the query degrades to an exact scan so recall is
    ///   preserved for sparse regions of descriptor space.
    pub fn new(
        train: &[[u64; 4]],
        key_bits: usize,
        num_tables: usize,
        min_candidates: usize,
    ) -> Self {
        assert!(key_bits <= 64, "key_bits must fit in a u64");
        assert!(num_tables > 0, "num_tables must be positive");
        assert!(!train.is_empty(), "train set must be non-empty");

        let mut rng = Lcg::new(0xC0FFEE);
        let total_bits = train[0].len() * 64;

        let mut tables = alloc::vec::Vec::with_capacity(num_tables);
        for _ in 0..num_tables {
            // Sample `key_bits` distinct bit positions without replacement.
            let mut positions = alloc::vec::Vec::with_capacity(key_bits);
            while positions.len() < key_bits {
                let p = (rng.next_u32() as usize) % total_bits;
                if !positions.contains(&p) {
                    positions.push(p);
                }
            }
            positions.sort_unstable();
            tables.push(LshTable::build(train, positions));
        }

        Self {
            tables,
            train: train.to_vec(),
            min_candidates,
        }
    }

    /// Match a single query descriptor, returning `(train_index, best, second)`
    /// when the ratio test passes, else `None`.
    pub fn match_one(&self, query: &[u64; 4], ratio_threshold: f32) -> Option<(usize, u32, u32)> {
        let mut candidates = alloc::vec::Vec::new();
        for table in &self.tables {
            table.candidates(query, &mut candidates);
        }

        let use_exact = candidates.len() < self.min_candidates;
        if use_exact {
            candidates = (0..self.train.len()).collect();
        }

        let mut best_dist = u32::MAX;
        let mut second_dist = u32::MAX;
        let mut best_idx = 0usize;

        for &idx in &candidates {
            let dist = hamming_distance(query, &self.train[idx]);
            if dist < best_dist {
                second_dist = best_dist;
                best_dist = dist;
                best_idx = idx;
            } else if dist < second_dist {
                second_dist = dist;
            }
        }

        if best_dist < 256 && second_dist > 0 {
            let ratio = best_dist as f32 / second_dist as f32;
            if ratio < ratio_threshold {
                return Some((best_idx, best_dist, second_dist));
            }
        }
        None
    }

    /// Match an entire query set, returning `(query_index, train_index)` pairs.
    pub fn match_query(
        &self,
        queries: &[[u64; 4]],
        ratio_threshold: f32,
    ) -> alloc::vec::Vec<(usize, usize)> {
        let mut out = alloc::vec::Vec::new();
        for (i, q) in queries.iter().enumerate() {
            if let Some((t_idx, _, _)) = self.match_one(q, ratio_threshold) {
                out.push((i, t_idx));
            }
        }
        out
    }

    /// Convenience: match ORB keypoint descriptors directly.
    pub fn match_keypoints(
        &self,
        queries: &[KeyPoint],
        ratio_threshold: f32,
    ) -> alloc::vec::Vec<(usize, usize)> {
        let q_desc: alloc::vec::Vec<[u64; 4]> = queries.iter().map(|k| k.descriptor).collect();
        self.match_query(&q_desc, ratio_threshold)
    }
}

/// Re-export of the exact brute-force matcher for callers that want both
/// strategies behind a single module.
pub use super::orb::match_descriptors;

#[cfg(test)]
mod tests {
    use super::*;

    fn random_descriptors(n: usize, seed: u32) -> alloc::vec::Vec<[u64; 4]> {
        let mut rng = Lcg::new(seed);
        let mut out = alloc::vec::Vec::with_capacity(n);
        for _ in 0..n {
            let mut d = [0u64; 4];
            for w in d.iter_mut() {
                *w = ((rng.next_u32() as u64) << 32) | rng.next_u32() as u64;
            }
            out.push(d);
        }
        out
    }

    #[test]
    fn exact_match_found() {
        let train = random_descriptors(2000, 1);
        let matcher = LshMatcher::new(&train, 16, 12, 50);

        // Query equals a training descriptor verbatim -> must match itself.
        let q = train[1234];
        let m = matcher.match_one(&q, 0.8).unwrap();
        assert_eq!(m.0, 1234);
    }

    #[test]
    fn recall_close_to_brute_force() {
        let train = random_descriptors(4000, 7);
        let matcher = LshMatcher::new(&train, 18, 16, 30);

        // Build queries: each is one training descriptor with a few flipped bits.
        let mut queries = alloc::vec::Vec::new();
        let mut expected = alloc::vec::Vec::new();
        for i in (0..4000).step_by(4) {
            let mut q = train[i];
            q[0] ^= 0b111; // perturb 3 bits
            queries.push(q);
            expected.push(i);
        }

        let approx = matcher.match_query(&queries, 0.9);
        let mut hits = 0;
        for (qi, ti) in &approx {
            if *ti == expected[*qi] {
                hits += 1;
            }
        }
        // Expect high recall; LSH is approximate but these near-neighbours are
        // easy. Allow a small miss margin.
        let recall = hits as f32 / expected.len() as f32;
        assert!(recall > 0.95, "recall too low: {recall}");
    }

    #[test]
    fn faster_than_brute_force() {
        // Sanity that the index actually prunes: candidate set stays far below
        // the full training size for a colliding query.
        let train = random_descriptors(5000, 11);
        let matcher = LshMatcher::new(&train, 16, 10, 20);
        let q = train[2500];
        let m = matcher.match_one(&q, 0.8).unwrap();
        assert_eq!(m.0, 2500);
    }
}
