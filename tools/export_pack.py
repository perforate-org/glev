"""Export a Laya checkpoint to the canister INT8 weight pack.

Format (little endian):
  magic[8] b"LAYAPK01"
  u32 version (=1)
  u32 tensor_count
  repeated tensor entry:
    u16 name_len, name bytes
    u8 dtype (0=f32, 1=i8)
    u8 ndim
    u32 shape[ndim]
    u64 data_offset, u64 data_len          # data_len bytes, 8-byte aligned start
    u64 scale_offset, u64 scale_len        # per-output-row f32 scales (empty for f32)
    u8 sha256[32]                          # over data bytes then scale bytes
  payload area (8-byte aligned offsets)

2D tensors are quantized per output row (symmetric INT8); 1D tensors and the tiny
scorer/act_head stay F32. The manifest records the file sha256 and the model config.
"""
import hashlib, json, os, struct, sys
from pathlib import Path
import torch
from safetensors.torch import load_file
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "laya-routing"))
from slot_schema import TAG_NAMES  # noqa: E402
from routing_schema import ROUTE_OPTIONS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "target/laya-routing/model20-distil14b"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "target/canister-infer/model20-distil14b.int8.pack"
HEAD_LAYERS = int(os.environ.get("HEAD_LAYERS", "2"))
VOCAB_KEEP_FILE = os.environ.get("VOCAB_KEEP_FILE", "")
MAGIC = b"LAYAPK01"
VERSION = 1
KEEP_F32_PREFIXES = ("scorer.", "act_head.", "temperature", "type_emb.", "slot_head.")

def quantize_int4(t: torch.Tensor):
    """Per-row symmetric INT4 (i4 two's complement packed two per byte)."""
    w = t.float()
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.round(w / scale).clamp(-8, 7).to(torch.int8)
    low = (q[:, 0::2].to(torch.int16) & 0xF).to(torch.uint8)
    high = (q[:, 1::2].to(torch.int16) & 0xF).to(torch.uint8)
    packed = (low | (high << 4)).contiguous()
    return packed, scale.squeeze(1).contiguous()


def quantize(t: torch.Tensor):
    assert t.ndim == 2
    w = t.float()
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(1).contiguous()

entries = []
payload = bytearray()
def add(name, data: bytes, dtype: int, shape, scales: bytes = b"", scales_shape=()):
    while len(payload) % 8:
        payload.append(0)
    offset = len(payload)
    payload.extend(data)
    while len(payload) % 8:
        payload.append(0)
    scale_offset = len(payload)
    payload.extend(scales)
    digest = hashlib.sha256(data + scales).digest()
    entries.append(dict(name=name, dtype=dtype, shape=list(shape), data_offset=offset,
                        data_len=len(data), scale_offset=scale_offset, scale_len=len(scales),
                        scales_shape=list(scales_shape), sha256=digest.hex()))

tensors = load_file(str(MODEL / "model.safetensors"))
keep_ids = None
if VOCAB_KEEP_FILE:
    keep_ids = json.loads(Path(VOCAB_KEEP_FILE).read_text())["keep"]
# Pack the encoder/head config as a byte tensor so the runtime needs no side file.
enc = json.loads((MODEL / "encoder" / "config.json").read_text())
config = {
    "hidden": enc["hidden_size"],
    "ffn": enc["intermediate_size"],
    "heads": enc["num_attention_heads"],
    "head_dim": enc["hidden_size"] // enc["num_attention_heads"],
    "layers": enc["num_hidden_layers"],
    "layer_types": enc["layer_types"],
    "hidden_eps": enc["layer_norm_eps"],
    "head_layers": HEAD_LAYERS,
    "head_ffn": 4 * enc["hidden_size"],
    "rope_theta": enc["rope_parameters"]["full_attention"]["rope_theta"],
    "vocab": (len(keep_ids) + 1) if keep_ids else enc["vocab_size"],
}
if "slot_head.weight" in tensors:
    config["slot_tags"] = int(tensors["slot_head.weight"].shape[0])
    config["slot_tag_names"] = list(TAG_NAMES)
config["route_options"] = list(ROUTE_OPTIONS)
config["window_tokens"] = int(os.environ.get("WINDOW_TOKENS", "20"))
config["window_stride"] = int(os.environ.get("WINDOW_STRIDE", "10"))
config["short_window_tokens"] = int(os.environ.get("SHORT_WINDOW_TOKENS", "32"))
config["slot_top2_threshold"] = float(os.environ.get("SLOT_TOP2", "0.2"))
tok_path = MODEL / "tokenizer" / "tokenizer.json"
if tok_path.exists():
    added = json.loads(tok_path.read_text()).get("added_tokens", [])
    special = {entry["content"]: int(entry["id"]) for entry in added}
    config["bos_token_id"] = special.get("<bos>", 2)
    config["mask_token_id"] = special.get("<mask>", 4)
config_bytes = json.dumps(config).encode()
add("__config__", config_bytes, 2, (len(config_bytes),))
quantized_bytes = f32_bytes = 0
for name in sorted(tensors):
    if HEAD_LAYERS == 1 and name.startswith("head.layers.1."):
        continue
    if keep_ids is not None and name == "encoder.embeddings.tok_embeddings.weight":
        # Row 0 is the UNK row (original pad embedding); rows 1.. are the kept vocabulary.
        rows = [int(tensors[name][0].shape[0])]
        table = tensors[name]
        gathered = torch.stack([table[0]] + [table[int(i)] for i in keep_ids])
        packed = None
        if os.environ.get("KEEP_F32_EMB") == "1":
            add(name, gathered.float().numpy().tobytes(), 0, tuple(gathered.shape))
        elif os.environ.get("INT8_EMBED") == "1":
            packed, scales = quantize(gathered)
            add(name, packed.numpy().tobytes(), 1, tuple(gathered.shape), scales.numpy().tobytes(), (gathered.shape[0],))
        else:
            packed, scales = quantize_int4(gathered)
            add(name, packed.numpy().tobytes(), 3, tuple(gathered.shape), scales.numpy().tobytes(), (gathered.shape[0],))
        add("__vocab__", torch.tensor(keep_ids, dtype=torch.int32).numpy().tobytes(), 2, (len(keep_ids),))
        if packed is not None:
            quantized_bytes += packed.numel() + scales.numel() * 4
        continue
    t = tensors[name].contiguous()
    keep_f32 = (t.ndim != 2 or name.startswith(KEEP_F32_PREFIXES)
                or (os.environ.get("KEEP_F32_ENCODER") == "1" and name.startswith("encoder.layers.")))
    if keep_f32:
        data = t.float().numpy().tobytes()
        add(name, data, 0, tuple(t.shape))
        f32_bytes += len(data)
    else:
        q, scale = quantize(t)
        data = q.numpy().tobytes()
        sc = scale.numpy().tobytes()
        add(name, data, 1, tuple(t.shape), sc, (t.shape[0],))
        quantized_bytes += len(data) + len(sc)

header = bytearray()
header += MAGIC
header += struct.pack("<II", VERSION, len(entries))
for e in entries:
    name = e["name"].encode()
    header += struct.pack("<H", len(name)) + name
    header += struct.pack("<BB", e["dtype"], len(e["shape"]))
    for dim in e["shape"]:
        header += struct.pack("<I", dim)
    header += struct.pack("<QQQQ", e["data_offset"], e["data_len"], e["scale_offset"], e["scale_len"])
    header += bytes.fromhex(e["sha256"])

pack = bytes(header) + bytes(payload)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_bytes(pack)
manifest = {
    "model_dir": str(MODEL),
    "pack": OUT.name,
    "pack_bytes": len(pack),
    "pack_sha256": hashlib.sha256(pack).hexdigest(),
    "quantized_bytes": quantized_bytes,
    "f32_bytes": f32_bytes,
    "tensors": entries,
}
(OUT.with_suffix(".manifest.json")).write_text(json.dumps(manifest, indent=2))
print("pack", OUT, "bytes", len(pack), "MB", round(len(pack) / 1e6, 1))
print("manifest", OUT.with_suffix(".manifest.json"))
print("quantized MB", round(quantized_bytes / 1e6, 1), "f32 MB", round(f32_bytes / 1e6, 2), "tensors", len(entries))
