# Pack tooling

- `export_pack.py` — exports a Laya checkpoint to the canister INT8/INT4 pack used by
  `gleaph-kernels-pack`. Environment knobs:
  - `HEAD_LAYERS` (default 2)
  - `VOCAB_KEEP_FILE` — JSOn `{keep: [sorted token ids]}`; when set, the embedding becomes
    `1 + kept` rows quantized to INT4 plus a `__vocab__` tensor (runtime binary-searches it).
  - Usage: `python export_pack.py <model_dir> <out.pack>`
- `build_vocab_keep.py` — tokenizes training/eval prompts with the Laya tokenizer and writes the
  kept-vocabulary JSON. `VOCAB_KEEP=N` keeps the N most frequent tokens (default 32000); specials
  are always kept. The production pack uses the used vocabulary plus every id below 32k, so generic
  English/Japanese tokens outside the routing corpus still resolve instead of hitting UNK.

These scripts need the prototype Python environment (`laya`, `torch`, `safetensors`), so they are
tooling, not part of the crates.
