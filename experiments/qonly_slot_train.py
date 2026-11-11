"""Joint question-only training: op routing + token-level BIO slot extraction (with QAT)."""
import json, math, os, shutil, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

import laya

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = Path(sys.argv[1])
OUT = Path(sys.argv[2])
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
DATA = Path(sys.argv[4])
CAP = int(os.environ.get("QONLY_MAXQ", "32"))
ORDER = ["citation-reach", "document-text-search", "shortest-path",
         "team-readable-documents", "variable-length-reach", "none-of-these"]
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from slot_schema import SLOT_TYPES, TAG_NAMES  # noqa: E402
NUM_TAGS = 1 + 2 * len(SLOT_TYPES)
T = 2.0
SEED = int(os.environ.get("QONLY_SEED", "90"))

device = torch.device("mps")
agent = laya.load(str(BASE), device="mps")
model = agent.model
hidden = model.encoder.config.hidden_size
slot_head = torch.nn.Linear(hidden, NUM_TAGS).to(device)
INIT_MODEL = os.environ.get("INIT_MODEL")
if INIT_MODEL:
    _full = load_file(str(Path(INIT_MODEL) / "model.safetensors"))
    model.load_state_dict({k: v for k, v in _full.items()
                           if not k.startswith("slot_head.")}, strict=False)
    slot_head.load_state_dict({k.removeprefix("slot_head."): v for k, v in _full.items()
                               if k.startswith("slot_head.")})
SLOT_INIT = os.environ.get("SLOT_INIT")
if SLOT_INIT:
    from safetensors.torch import load_file as _load_file
    _state = _load_file(str(Path(SLOT_INIT) / "model.safetensors"))
    slot_head.load_state_dict({k.removeprefix("slot_head."): v for k, v in _state.items()
                               if k.startswith("slot_head.")})


class FakeQuantInt8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values):
        scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        return torch.round(values / scale).clamp(-127, 127) * scale

    @staticmethod
    def backward(ctx, grad):
        return grad


if os.environ.get("QAT_ACT") == "1":
    def pre_hook(_module, inputs):
        return (FakeQuantInt8.apply(inputs[0]),)

    for module in model.encoder.modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(pre_hook)


def forward_both(input_ids, attn, marker_pos, marker_mask, qtype):
    h = model.encoder(input_ids=input_ids, attention_mask=attn).last_hidden_state
    h = h + model.type_emb(qtype)[:, None, :]
    idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
    m = torch.gather(h, 1, idx)
    logits = model.scorer(m).squeeze(-1).float().masked_fill(~marker_mask, -1e4)
    return logits, slot_head(h)


rows = []
for line in open(DATA):
    line = line.strip()
    if line:
        rows.append(json.loads(line))
print("rows", len(rows), flush=True)


def collate(items):
    maxlen = max(len(r["ids"]) for r in items)
    input_ids = torch.zeros((len(items), maxlen), dtype=torch.long)
    attn = torch.zeros_like(input_ids)
    tags = torch.zeros((len(items), maxlen), dtype=torch.long)
    tag_mask = torch.zeros((len(items), maxlen), dtype=torch.bool)
    marker_pos = torch.zeros((len(items), 6), dtype=torch.long)
    gold = torch.zeros(len(items), dtype=torch.long)
    for row, item in enumerate(items):
        ids = item["ids"]
        input_ids[row, :len(ids)] = torch.tensor(ids)
        attn[row, :len(ids)] = 1
        # tags correspond to question tokens only (ids[1:1+len(tags)])
        mask_value = item["tag_mask"]
        for index, tag in enumerate(item["tags"]):
            position = 1 + index
            if position < maxlen:
                tags[row, position] = tag
                if isinstance(mask_value, list):
                    tag_mask[row, position] = bool(
                        mask_value[index] if index < len(mask_value) else False)
                else:
                    tag_mask[row, position] = bool(mask_value)
        marker_pos[row] = torch.tensor(item["markers"])
        gold[row] = ORDER.index(item["gold"]) if item["gold"] in ORDER else ORDER.index("none-of-these")
    return (input_ids.to(device), attn.to(device), marker_pos.to(device),
            torch.ones((len(items), 6), dtype=torch.bool, device=device),
            torch.zeros(len(items), dtype=torch.long, device=device),
            tags.to(device), tag_mask.to(device), gold.to(device))


if os.environ.get("FREEZE_ENCODER") == "1":
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
optimizer = torch.optim.AdamW([
    {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 3e-5},
    {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
        + list(slot_head.parameters()), "lr": 3e-4},
], weight_decay=0.01)
batch = 16
steps = math.ceil(len(rows) / batch)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * steps)
SLOT_WEIGHT = float(os.environ.get("SLOT_WEIGHT", "1.0"))

for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(SEED + epoch))
    started = time.time()
    total_op = total_slot = 0.0
    for step in range(steps):
        chunk = [rows[i] for i in order[step * batch:(step + 1) * batch]]
        input_ids, attn, marker_pos, marker_mask, qtype, tags, tag_mask, gold = collate(chunk)
        logits, tag_logits = forward_both(input_ids, attn, marker_pos, marker_mask, qtype)
        op_loss = F.cross_entropy(logits.float(), gold)
        slot_loss = F.cross_entropy(tag_logits.reshape(-1, NUM_TAGS), tags.reshape(-1),
                                    reduction="none")
        slot_loss = (slot_loss * tag_mask.reshape(-1).float()).sum() / tag_mask.sum().clamp_min(1)
        loss = op_loss + SLOT_WEIGHT * slot_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in list(model.parameters()) + list(slot_head.parameters())
             if p.requires_grad], 1.0)
        optimizer.step()
        scheduler.step()
        if os.environ.get("QAT_INT8") == "1":
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if not name.startswith("encoder.layers.") or param.ndim != 2:
                        continue
                    scale = param.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
                    param.copy_(torch.round(param / scale).clamp(-127, 127) * scale)
        total_op += float(op_loss)
        total_slot += float(slot_loss)
        if step % 100 == 0:
            print(f"epoch {epoch+1}/{EPOCHS} step {step}/{steps} op {float(op_loss):.4f} "
                  f"slot {float(slot_loss):.4f}", flush=True)
    print(f"epoch {epoch+1} op {total_op/steps:.4f} slot {total_slot/steps:.4f} "
          f"time {time.time()-started:.0f}s", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
for name in ("tokenizer", "encoder", "rl_agent_config.json", "questions.json", "train_report.json"):
    src = BASE / name
    if src.is_dir():
        shutil.copytree(src, OUT / name, dirs_exist_ok=True)
    elif src.exists():
        shutil.copy2(src, OUT / name)
state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
state.update({f"slot_head.{k}": v.detach().cpu().contiguous() for k, v in slot_head.state_dict().items()})
save_file(state, str(OUT / "model.safetensors"))
print("saved", OUT, flush=True)
