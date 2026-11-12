# On-chain tokenizer benchmark (2026-11-12)

Question: can the inference canister own tokenization, so the Router can accept question text and
clients no longer carry a 34 MB tokenizer?

## Asset facts (pinned `glev-0.1.0` tokenizer)

- 34,363,285 bytes of HuggingFace `tokenizer.json`.
- BPE, vocabulary 256,000, merges 580,604, `added_tokens` 249.
- Normalizer: Replace `" "` → `"▁"`; pre-tokenizer: Metaspace (`prepend_scheme=always`, `split=true`).
- The asset carries `truncation.max_length = 48`; the SDK calls `with_truncation(None)`, so the
  on-chain runtime must not inherit that limit.

## IC constraints

- wasm code section: 12 MiB; total wasm: 100 MiB.
- update call: 40B instructions; install/upgrade: 300B; query: 5B.

## Probe

`crates/tokenizer-probe` (stock `tokenizers 0.22`) with a deterministic getrandom backend:

- `__getrandom_v03_custom` fills zeros; `ahash`'s `RandomState` needs a successful fill.
  `ic-dummy-getrandom-for-wasm` returns an error and would panic in `ahash`.
- Tokenizer JSON is uploaded in 19 × 1.9 MB chunks into the heap, parsed once in an update, and
  persisted with `stable_save` for the upgrade measurement.
- `performance_counter(0)` deltas are returned by `admin_install_finish`, `tokenize` and
  `post_upgrade`.
- Driver: `cargo run -p glev-tokenizer-probe --example bench`, with `PROBE_WASM`,
  `GLEV_TOKENIZER`, `POCKET_IC_BIN`.

## Results

| Measurement | Result |
| --- | --- |
| wasm | 3.6 MB (code-section limit 12 MiB) |
| install load (parse 34 MB JSON + persist) | **9,852,047,100 instructions** (one 40B update) |
| upgrade load (restore + parse in `post_upgrade`) | **9,840,391,974 instructions** (300B budget) |
| short English (13 tokens) | 386,298 instructions |
| medium English (16 tokens) | 441,652 instructions |
| long English (40 tokens) | 1,032,379 instructions |
| short Japanese (16 tokens) | 231,026 instructions |
| long Japanese (48 tokens) | 517,977 instructions |
| URL (24 tokens) | 370,371 instructions |

- Token ids matched the native `tokenizers` reference exactly for every sample, including the
  post-upgrade reload.
- Tokenization is **~0.2–1% of the <=32-token forward** (0.23–1.03M versus ~0.1B) and <0.05% of
  the estimated 256-token forward: far below the model, but not four orders of magnitude below the
  old ~18.5B figure (that was a different, 14-layer model).
- The 9.85B load fits a normal 40B update and trivially fits the 300B install/upgrade budget;
  production should still load once at install/upgrade, not per message.
- The probe keeps the 34 MB JSON in heap and persists it with `stable_save`. A production layout
  should read the stable blob, parse once, drop the JSON buffer, and measure the remaining heap
  beside the 328 MB model.

## Verdict

**Go.** The stock `tokenizers` crate is viable on IC with a deterministic getrandom backend. The
compact BPE exporter is not required for compatibility or cost; it remains an optional load-size
optimisation (~9.9 MB versus 34 MB JSON).

Next: an ADR for `route_and_extract_text` — the inference canister owns the tokenizer, the Router
forwards question text, and the SDK drops its local tokenizer dependency. Quota units then need a
text-based proxy because the token count is only known after tokenization.

## Status

- [x] Asset analysis and native reference measurement
- [x] Stock-crate wasm feasibility check (accepted with custom backend)
- [x] Probe canister + correctness gate
- [x] Instruction benchmark and go/no-go
- Compact exporter: not needed for the first move; keep as an optional follow-up
