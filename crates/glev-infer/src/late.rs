//! Late interaction (MaxSim) over an embedding model's token vectors, for `RERANK`.
//!
//! The encoder's final token vectors (after the final norm, special tokens included) are each
//! L2-normalized, projected by a trained linear head (`hidden -> dims`) and normalized again. A
//! document passage keeps at most `cap` of them: a longer one is reduced by Ward clustering to
//! `cap` cluster means (normalized again). Each kept vector is stored ColBERTv2-style: the id of
//! its nearest centroid and two bits per dimension of the residual, quantized with global cutoffs
//! and reconstructed with global bucket weights. A query is scored against a stored passage by
//! `sum_q max_d q . d`, `d` being the normalized reconstruction.
//!
//! A passage's stored form is a fixed number of `u32` words ([`LateInteraction::tail_words`]), so
//! a vector index can keep it beside the passage vector:
//!
//! | words | content |
//! | --- | --- |
//! | 1 | the number of stored vectors `n` (`0..=cap`) |
//! | `ceil(cap / 2)` | centroid ids, two `u16` per word, the even vector in the low half |
//! | `cap * ceil(2 * dims / 32)` | per vector, two bits per dimension, lowest dimension first |
//!
//! Slots past `n` are zero.

use serde::Deserialize;

use crate::embedding::take_vector;
use crate::pack::Pack;

/// Bits per residual dimension; the only width this format stores.
const BITS: usize = 2;
/// Residual buckets.
const BUCKETS: usize = 1 << BITS;

/// The `late_interaction` entry of an embedding pack's config.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct LateConfig {
    /// Projected dimensions per token vector.
    pub dims: usize,
    /// Residual centroids.
    pub centroids: usize,
    /// Bits per residual dimension; must be 2.
    pub bits: usize,
    /// Most vectors one passage keeps.
    pub cap: usize,
}

/// The trained head and the residual codebook.
pub struct LateInteraction {
    cfg: LateConfig,
    hidden: usize,
    /// `hidden x dims`, row-major: `y = x W`.
    head: Vec<f32>,
    /// `centroids x dims`, row-major, each row unit length.
    centroids: Vec<f32>,
    cutoffs: [f32; BUCKETS - 1],
    weights: [f32; BUCKETS],
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        for x in v {
            *x /= norm;
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    crate::kernels::dot_f32(a, b)
}

impl LateInteraction {
    /// Reads the head and codebook (`late.head`, `late.centroids`, `late.cutoffs`,
    /// `late.weights`) for a model of `hidden` dimensions.
    pub fn from_pack(pack: &mut Pack, cfg: LateConfig, hidden: usize) -> Result<Self, String> {
        if cfg.bits != BITS {
            return Err(format!("late_interaction: {} bits unsupported", cfg.bits));
        }
        if cfg.dims == 0 || cfg.cap == 0 || cfg.centroids == 0 || cfg.centroids > 1 << 16 {
            return Err("late_interaction: dims, cap and centroids must be positive".into());
        }
        let head = take_vector(pack, "late.head", hidden * cfg.dims)?;
        let centroids = take_vector(pack, "late.centroids", cfg.centroids * cfg.dims)?;
        let cutoffs = take_vector(pack, "late.cutoffs", BUCKETS - 1)?;
        let weights = take_vector(pack, "late.weights", BUCKETS)?;
        Self::new(cfg, hidden, head, centroids, &cutoffs, &weights)
    }

    /// Builds from parts (tests and exporters).
    pub fn new(
        cfg: LateConfig,
        hidden: usize,
        head: Vec<f32>,
        centroids: Vec<f32>,
        cutoffs: &[f32],
        weights: &[f32],
    ) -> Result<Self, String> {
        if head.len() != hidden * cfg.dims || centroids.len() != cfg.centroids * cfg.dims {
            return Err("late_interaction: tensor shapes do not match the config".into());
        }
        let cutoffs: [f32; BUCKETS - 1] = cutoffs
            .try_into()
            .map_err(|_| "late_interaction: three cutoffs expected")?;
        let weights: [f32; BUCKETS] = weights
            .try_into()
            .map_err(|_| "late_interaction: four weights expected")?;
        Ok(Self {
            cfg,
            hidden,
            head,
            centroids,
            cutoffs,
            weights,
        })
    }

    pub fn config(&self) -> &LateConfig {
        &self.cfg
    }

    fn code_words(&self) -> usize {
        (BITS * self.cfg.dims).div_ceil(32)
    }

    /// Words of one passage's stored form.
    pub fn tail_words(&self) -> usize {
        1 + self.cfg.cap.div_ceil(2) + self.cfg.cap * self.code_words()
    }

    /// Projects encoder token vectors (`seq x hidden`, row-major) to `seq x dims` unit vectors.
    pub fn project(&self, tokens: &[f32]) -> Vec<f32> {
        let (hidden, dims) = (self.hidden, self.cfg.dims);
        let mut out = vec![0f32; tokens.len() / hidden * dims];
        let mut x = vec![0f32; hidden];
        for (row, y) in tokens.chunks_exact(hidden).zip(out.chunks_exact_mut(dims)) {
            x.copy_from_slice(row);
            normalize(&mut x);
            for (xi, w) in x.iter().zip(self.head.chunks_exact(dims)) {
                for (yj, wij) in y.iter_mut().zip(w) {
                    *yj += xi * wij;
                }
            }
            normalize(y);
        }
        out
    }

    fn nearest_centroid(&self, v: &[f32]) -> usize {
        let mut best = (0, f32::NEG_INFINITY);
        for (i, c) in self.centroids.chunks_exact(self.cfg.dims).enumerate() {
            let s = dot(v, c);
            if s > best.1 {
                best = (i, s);
            }
        }
        best.0
    }

    fn bucket(&self, r: f32) -> u32 {
        self.cutoffs.iter().filter(|c| **c <= r).count() as u32
    }

    /// The stored form of a passage's projected vectors (`n x dims`), reduced to
    /// [`LateConfig::cap`] vectors first when longer.
    pub fn pack(&self, projected: &[f32]) -> Vec<u32> {
        let dims = self.cfg.dims;
        let kept = if projected.len() / dims > self.cfg.cap {
            ward_reduce(projected, dims, self.cfg.cap)
        } else {
            projected.to_vec()
        };
        let n = kept.len() / dims;
        let ids_at = 1;
        let codes_at = ids_at + self.cfg.cap.div_ceil(2);
        let mut words = vec![0u32; self.tail_words()];
        words[0] = n as u32;
        for (t, v) in kept.chunks_exact(dims).enumerate() {
            let id = self.nearest_centroid(v);
            words[ids_at + t / 2] |= (id as u32) << (16 * (t % 2));
            let c = &self.centroids[id * dims..(id + 1) * dims];
            let code = &mut words[codes_at + t * self.code_words()..][..self.code_words()];
            for (d, (x, cd)) in v.iter().zip(c).enumerate() {
                let bit = BITS * d;
                code[bit / 32] |= self.bucket(x - cd) << (bit % 32);
            }
        }
        words
    }

    /// The stored vectors of a passage, reconstructed and normalized (`n x dims`).
    pub fn unpack(&self, tail: &[u32]) -> Result<Vec<f32>, String> {
        let dims = self.cfg.dims;
        if tail.len() != self.tail_words() {
            return Err("late tail: wrong length".into());
        }
        let n = tail[0] as usize;
        if n > self.cfg.cap {
            return Err("late tail: more vectors than the cap".into());
        }
        let codes_at = 1 + self.cfg.cap.div_ceil(2);
        let mut out = vec![0f32; n * dims];
        let words = self.code_words();
        for (t, v) in out.chunks_exact_mut(dims).enumerate() {
            let id = ((tail[1 + t / 2] >> (16 * (t % 2))) & 0xFFFF) as usize;
            let c = self
                .centroids
                .get(id * dims..(id + 1) * dims)
                .ok_or("late tail: centroid id out of range")?;
            let code = &tail[codes_at + t * words..][..words];
            // Each code word holds 16 dimensions of 2 bits, lowest first.
            for ((o, cd), word) in v.chunks_mut(16).zip(c.chunks(16)).zip(code) {
                for (k, (o, cd)) in o.iter_mut().zip(cd).enumerate() {
                    *o = cd + self.weights[(word >> (2 * k)) as usize & (BUCKETS - 1)];
                }
            }
            let norm = dot(v, v).sqrt();
            if norm > 0.0 && norm.is_finite() {
                let inv = 1.0 / norm;
                v.iter_mut().for_each(|x| *x *= inv);
            }
        }
        Ok(out)
    }

    /// `sum_q max_d q . d` of projected query vectors against a stored passage; 0 for a passage
    /// with no vectors.
    pub fn score(&self, query: &[f32], tail: &[u32]) -> Result<f32, String> {
        let doc = self.unpack(tail)?;
        Ok(maxsim(query, &doc, self.cfg.dims))
    }
}

/// `sum_q max_d q . d` over row-major `dims`-wide vectors.
pub fn maxsim(query: &[f32], doc: &[f32], dims: usize) -> f32 {
    if doc.is_empty() || dims == 0 {
        return 0.0;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        maxsim_simd128(query, doc, dims)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    query
        .chunks_exact(dims)
        .map(|q| {
            doc.chunks_exact(dims)
                .map(|d| dot(q, d))
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .sum()
}

/// [`maxsim`] over vectors loaded once into SIMD lanes, so the inner loop is only multiply-adds
/// (the sum per pair is in the order of [`crate::kernels::dot_f32`]). The 64-wide head's vectors
/// are 16 lanes, unrolled, with the document vector held in registers across the query.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn maxsim_simd128(query: &[f32], doc: &[f32], dims: usize) -> f32 {
    if dims == 64 {
        maxsim_lanes::<16>(query, doc)
    } else {
        query
            .chunks_exact(dims)
            .map(|q| {
                doc.chunks_exact(dims)
                    .map(|d| dot(q, d))
                    .fold(f32::NEG_INFINITY, f32::max)
            })
            .sum()
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn maxsim_lanes<const L: usize>(query: &[f32], doc: &[f32]) -> f32 {
    use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat, v128};

    let load = |values: &[f32]| -> Vec<[v128; L]> {
        values
            .chunks_exact(4 * L)
            .map(|row| {
                let mut lanes = [f32x4_splat(0.0); L];
                for (lane, c) in lanes.iter_mut().zip(row.chunks_exact(4)) {
                    *lane = f32x4(c[0], c[1], c[2], c[3]);
                }
                lanes
            })
            .collect()
    };
    let (query, doc) = (load(query), load(doc));
    let mut best = vec![f32::NEG_INFINITY; query.len()];
    for d in &doc {
        for (b, q) in best.iter_mut().zip(&query) {
            let mut acc = f32x4_splat(0.0);
            for lane in 0..L {
                acc = f32x4_add(acc, f32x4_mul(q[lane], d[lane]));
            }
            let s = f32x4_extract_lane::<0>(acc)
                + f32x4_extract_lane::<1>(acc)
                + f32x4_extract_lane::<2>(acc)
                + f32x4_extract_lane::<3>(acc);
            *b = b.max(s);
        }
    }
    best.iter().sum()
}

/// Ward clustering of `n x dims` vectors down to `k` clusters (scipy's `linkage(method="ward")`
/// cut by `fcluster(k, "maxclust")`), returning the normalized cluster means ordered by each
/// cluster's smallest member.
pub fn ward_reduce(vectors: &[f32], dims: usize, k: usize) -> Vec<f32> {
    let n = vectors.len() / dims;
    if n <= k {
        return vectors.to_vec();
    }
    let merges = ward_merges(vectors, dims);
    // Ward's heights are monotone, so the k-cluster cut applies the n - k lowest merges.
    let mut order: Vec<usize> = (0..merges.len()).collect();
    order.sort_by(|a, b| merges[*a].2.total_cmp(&merges[*b].2).then(a.cmp(b)));
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for &m in order.iter().take(n - k) {
        let (a, b, _) = merges[m];
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        let (lo, hi) = (ra.min(rb), ra.max(rb));
        parent[hi] = lo;
    }
    let mut sums: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut slot = vec![usize::MAX; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        if slot[r] == usize::MAX {
            slot[r] = sums.len();
            sums.push((i, vec![0f32; dims]));
        }
        for (s, x) in sums[slot[r]]
            .1
            .iter_mut()
            .zip(&vectors[i * dims..(i + 1) * dims])
        {
            *s += x;
        }
    }
    let mut out = Vec::with_capacity(sums.len() * dims);
    for (_, mut v) in sums {
        normalize(&mut v);
        out.extend_from_slice(&v);
    }
    out
}

/// The merges of Ward's agglomerative clustering, as (a, b, height) where `a` and `b` are any
/// members of the two merged clusters, by the nearest-neighbour chain in O(n^2).
fn ward_merges(vectors: &[f32], dims: usize) -> Vec<(usize, usize, f64)> {
    let n = vectors.len() / dims;
    // Squared Euclidean distances; Ward's Lance-Williams update keeps them as Ward's criterion
    // (doubled), whose order is scipy's.
    let mut d = vec![0f64; n * n];
    for i in 0..n {
        for j in i + 1..n {
            let a = &vectors[i * dims..(i + 1) * dims];
            let b = &vectors[j * dims..(j + 1) * dims];
            let s: f64 = a
                .iter()
                .zip(b)
                .map(|(x, y)| f64::from(x - y) * f64::from(x - y))
                .sum();
            d[i * n + j] = s;
            d[j * n + i] = s;
        }
    }
    let mut size = vec![1f64; n];
    let mut active = vec![true; n];
    let mut merges = Vec::with_capacity(n - 1);
    let mut chain: Vec<usize> = Vec::new();
    let mut remaining = n;
    while remaining > 1 {
        if chain.is_empty() {
            chain.push(active.iter().position(|a| *a).unwrap_or(0));
        }
        let a = *chain.last().unwrap_or(&0);
        let prev = chain.len().checked_sub(2).map(|i| chain[i]);
        // Nearest active neighbour of `a`, preferring the previous chain element on ties.
        let mut best = prev.unwrap_or(usize::MAX);
        let mut best_d = prev.map_or(f64::INFINITY, |p| d[a * n + p]);
        for j in 0..n {
            if j != a && active[j] && d[a * n + j] < best_d {
                best = j;
                best_d = d[a * n + j];
            }
        }
        if Some(best) == prev {
            chain.pop();
            chain.pop();
            let (i, j) = (a.min(best), a.max(best));
            merges.push((i, j, best_d.sqrt()));
            // Merge j into i.
            for k in 0..n {
                if active[k] && k != i && k != j {
                    let (si, sj, sk) = (size[i], size[j], size[k]);
                    let v = ((si + sk) * d[i * n + k] + (sj + sk) * d[j * n + k]
                        - sk * d[i * n + j])
                        / (si + sj + sk);
                    d[i * n + k] = v;
                    d[k * n + i] = v;
                }
            }
            size[i] += size[j];
            active[j] = false;
            remaining -= 1;
        } else {
            chain.push(best);
        }
    }
    merges
}

#[cfg(test)]
mod tests {
    use super::{LateConfig, LateInteraction, maxsim, ward_reduce};

    fn unit(v: &[f32]) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }

    fn toy() -> LateInteraction {
        // hidden 3 -> dims 2, four centroids on the axes.
        let cfg = LateConfig {
            dims: 2,
            centroids: 4,
            bits: 2,
            cap: 3,
        };
        let head = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let centroids = vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
        LateInteraction::new(
            cfg,
            3,
            head,
            centroids,
            &[-0.1, 0.0, 0.1],
            &[-0.2, -0.05, 0.05, 0.2],
        )
        .expect("toy")
    }

    #[test]
    fn a_passage_packs_into_fixed_words_and_scores_by_its_reconstruction() {
        let late = toy();
        assert_eq!(late.tail_words(), 1 + 2 + 3);
        let tokens = [1.0, 0.1, 5.0, 0.0, 1.0, 0.0];
        let projected = late.project(&tokens);
        assert_eq!(projected.len(), 4);
        let tail = late.pack(&projected);
        assert_eq!(tail.len(), late.tail_words());
        assert_eq!(tail[0], 2);
        let doc = late.unpack(&tail).expect("unpack");
        for (a, b) in doc
            .as_chunks::<2>()
            .0
            .iter()
            .zip(projected.as_chunks::<2>().0)
        {
            assert!(super::dot(a, b) > 0.98, "{a:?} vs {b:?}");
        }
        let q = unit(&[1.0, 0.0]);
        let s = late.score(&q, &tail).expect("score");
        assert!((s - maxsim(&q, &doc, 2)).abs() < 1e-6);
        assert!(late.score(&q, &tail[1..]).is_err());
    }

    #[test]
    fn a_long_passage_is_reduced_to_the_cap() {
        let late = toy();
        let projected: Vec<f32> = (0..10)
            .flat_map(|i| {
                let a = i as f32 * 0.3;
                [a.cos(), a.sin()]
            })
            .collect();
        let tail = late.pack(&projected);
        assert_eq!(tail[0], 3);
    }

    #[test]
    fn ward_matches_the_textbook_merges_on_points_on_a_line() {
        // 1-d points 0, 1, 10, 11, 30: two pairs merge first, then the pairs, then 30.
        let pts = [0.0f32, 1.0, 10.0, 11.0, 30.0];
        let merges = super::ward_merges(&pts, 1);
        let mut pairs: Vec<(usize, usize)> = merges.iter().map(|m| (m.0, m.1)).collect();
        pairs.sort_unstable();
        assert!(pairs.contains(&(0, 1)) && pairs.contains(&(2, 3)));
        let three = ward_reduce(&pts, 1, 3);
        // Means 0.5, 10.5, 30 normalized to 1.0 each (1-d), one per cluster.
        assert_eq!(three.len(), 3);
        // scipy: Z heights for these points are 1.0, 1.0, 14.142..., 34.5...
        let mut h: Vec<f64> = merges.iter().map(|m| m.2).collect();
        h.sort_by(f64::total_cmp);
        assert!((h[0] - 1.0).abs() < 1e-9 && (h[1] - 1.0).abs() < 1e-9);
        assert!((h[2] - 200f64.sqrt()).abs() < 1e-9, "{h:?}");
    }
}
