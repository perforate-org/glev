# late-v1: RERANK late-interaction artifacts

These files are written by `experiments/decision_rag/export_late.py`, for the Rust side to ship in the embedding image. They are the artifacts measured in `results-2026-12-06.md`, in the 2026-12-07 sections.

## Model

- **Model:** bekko-embedding-v1-a8m, `hotchpotch/bekko-embedding-v1-a8m`, Hugging Face revision `c721113d59a1d91b447450324f51c4b3332c924a`.
- **Files as used here:** `target/bekko/model`, which is the same as that revision:
  - `model.safetensors`: sha256 `5db74812b69eb6c17845f5ecaab533e6e0816877fcf9639a25dd187862d0e885`;
  - `tokenizer.json`: sha256 `8bd47075711f75a143d1b78e01a41cc65c1c591b00d3cfeffc23db07adce1392`.
- **Run settings:**
  - Python side: sentence-transformers 6.3.0, transformers 5.26.0, torch 2.15.0.
  - Token vectors were taken on MPS with float32 weights, as `maxsim.Tokens` gives them: the final hidden state for every token, special tokens kept (`bos` id 2 first, `eos` id 1 last), max_seq 512, each vector L2-normalised.
- **Rust packs:** `target/bekko/packs/a8m.*.pack` were built from the same `target/bekko/model`. The f32 pack has sha256 `fa31b786…`.
- **Fixture tolerance:** the fixture's vectors come from that PyTorch run, so a Rust forward pass with the f32 pack should match them to float tolerance, not bit for bit.

## Files

| file | content |
|---|---|
| `head.f32` | W, 384 × 64, row-major, little-endian f32. Projected token = normalize(x · W), where x is the L2-normalised bekko token vector (1 × 384). |
| `centroids.f32` | 1024 × 64 residual centroids, row-major LE f32. Each is unit-norm. |
| `quant.json` | dims 64, centroids 1024, bits 2, cap 128, hidden 384, `cutoffs` (3) and `weights` (4) |
| `fixture.json` | parity cases, described below |

The head is the 16-language 64-d head: `maxsim_multi.py`'s `all` variant, cached as `maxsim-cache/head-all-64.npy`.

The codec is ColBERTv2-style and is built as `maxsim_compress.Residual(sample, 1024)`:
- **Sample:** 262,144 tokens drawn with `default_rng(1)` from the multilingual training split's token cache, then projected.
- **Centroids:** spherical k-means, 10 iterations, initialised from `default_rng(1)`.
- **Cutoffs:** the residual quartiles, pooled over all dimensions.
- **Weights:** the 1/8, 3/8, 5/8 and 7/8 quantiles of the residual.

Rebuilt this way, the codec gives held-out nDCG@10 at β 0.5 (uncapped) of ja 0.662 and fr 0.549, the same as the reported 2-bit / 1024 numbers.

## Encoding and scoring

1. Project each token: p = normalize(x · W).
2. Cap a document at 128 vectors. A longer document is reduced by Ward clustering (`scipy` `linkage(method="ward")`, then `fcluster(..., 128, "maxclust")`). Each cluster becomes its mean, renormalised, and clusters are ordered by their smallest member index. MaxSim does not depend on this order.
3. Encode each capped vector d:
   - id = argmax over centroids of d · c;
   - per dimension, bucket = digitize(d − c[id], cutoffs), giving 0..3: below the first cutoff is 0, at or above the last is 3, and a value equal to a cutoff goes up.
4. Store 1 centroid id (u16) and 64 × 2 bits per vector, which is 18 bytes per vector.
5. Reconstruct as normalize(c[id] + weights[bucket]).
6. Score as MaxSim = Σ over query tokens of the max over document vectors of q · reconstructed. The query stays float: projected, not quantised.
7. RERANK then mixes this with the fused score: β · minmax(MaxSim) + (1 − β) · minmax(cc) over the candidate window. The measured default is β 0.5. A long document is scored by its top 1–2 dense-matched passages.

`quant.json` keeps the cutoffs and weights at float64 precision. Using them as f32 in Rust changes a bucket only for a residual within about 1e-8 of a cutoff.

## fixture.json

There are three pairs:

| lang | source | query tokens | doc tokens | capped |
|---|---|---:|---:|---|
| ja | MIRACL-ja held-out query and a judged-relevant passage | 8 | 146 | yes, to 128 |
| fr | MIRACL-fr held-out query and a judged-relevant passage | 13 | 145 | yes, to 128 |
| en | MLDR-en query and the dense-best passage of its relevant page | 14 | 100 | no |

Each pair holds:
- the texts;
- `query_token_ids` and `doc_token_ids`, as the tokenizer gives them with bos/eos, truncated at 512;
- `query_vectors` and `doc_vectors`, after the head and normalisation;
- `doc_vectors_capped`, present only when the doc was capped;
- `centroid_ids` and `buckets` (per capped vector, per dimension);
- three MaxSim scores:
  - `maxsim_float_uncapped`: float, uncapped;
  - `maxsim_float_capped`: float, capped;
  - `maxsim_residual`: capped and reconstructed from the codes.

Vectors are rounded to 6 decimals. The scores were computed from the unrounded float32 vectors.
