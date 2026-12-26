import json
import math
import os
import shutil
import numpy as np
import torch
from tokenizers import Tokenizer
from model import GPT, Config

BASE = "base_final.pt"   # pretrained model (never modified)
CKPT = "sft_ckpt.pt"     # progress of this training
OUT = "sft_final.pt"     # final chat model
MAX_LEN = 512
BATCH = 16
ACCUM = 2                # 16 x 2 = 32 examples per update
EPOCHS = 3               # passes over the data
LR = 5e-5                # small, so the model does not forget
WARMUP = 100
SAVE_EVERY = 200
device = "cuda"

tok = Tokenizer.from_file("tokenizer.json")
EOT = tok.token_to_id("<|endoftext|>")
USER = tok.token_to_id("<|user|>")
BOT = tok.token_to_id("<|assistant|>")

# 1) Turn every example into: <user> question <assistant> answer <end>
with open("alpaca_data_cleaned.json", encoding="utf-8") as f:
    raw = json.load(f)

examples = []
for ex in raw:
    question = ex["instruction"]
    if ex.get("input"):
        question += "\n" + ex["input"]
    prompt = [USER] + tok.encode(question).ids + [BOT]
    answer = tok.encode(ex["output"]).ids + [EOT]
    if len(prompt) + len(answer) <= MAX_LEN + 1:
        examples.append((prompt, answer))

order = np.random.default_rng(0).permutation(len(examples))
val_set = [examples[i] for i in order[:500]]      # never trained on
train_set = [examples[i] for i in order[500:]]

per_step = BATCH * ACCUM
steps_per_epoch = len(train_set) // per_step
total_steps = steps_per_epoch * EPOCHS
print(f"Examples: {len(train_set):,} train, {len(val_set)} val | steps: {total_steps:,}")

def make_batch(items):
    length = max(len(p) + len(a) for p, a in items) - 1
    x = torch.full((len(items), length), EOT)
    y = torch.full((len(items), length), -100)    # -100 = ignored by the loss
    for row, (p, a) in enumerate(items):
        full = torch.tensor(p + a)
        n = len(full) - 1
        x[row, :n] = full[:-1]
        y[row, len(p) - 1:n] = full[len(p):]      # learn the answer only
    return x.to(device), y.to(device)

def forward(items):
    x, y = make_batch(items)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x, y)[1]

@torch.no_grad()
def validate():
    model.eval()
    losses = [forward(val_set[i:i + BATCH]).item() for i in range(0, len(val_set), BATCH)]
    model.train()
    return sum(losses) / len(losses)

def get_lr(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    t = (step - WARMUP) / (total_steps - WARMUP)
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))

if not os.path.exists(BASE):
    shutil.copy("ckpt.pt", BASE)                  # keep a copy of the base model

model = GPT(Config).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, fused=True)
step = 0
if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    step = ck["step"]
    print("Resumed at step", step)
else:
    ck = torch.load(BASE, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    print("Loaded base model")
del ck

def save():
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step},
               "sft.tmp")
    os.replace("sft.tmp", CKPT)

print(f"Val loss at start: {validate():.3f}")
try:
    while step < total_steps:
        epoch, i = divmod(step, steps_per_epoch)
        perm = np.random.default_rng(100 + epoch).permutation(len(train_set))
        ids = perm[i * per_step:(i + 1) * per_step]
        for group in opt.param_groups:
            group["lr"] = get_lr(step)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for a in range(ACCUM):
            loss = forward([train_set[j] for j in ids[a * BATCH:(a + 1) * BATCH]]) / ACCUM
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 20 == 0:
            print(f"step {step}/{total_steps} | epoch {epoch + 1} | loss {total:.3f}")
        if step % SAVE_EVERY == 0:
            save()
            print(f"Saved | val loss {validate():.3f}")
except KeyboardInterrupt:
    save()
    print(f"\nStopped and saved at step {step}. Run again to continue.")
else:
    save()
    torch.save({"model": model.state_dict(), "step": step}, OUT)
    print(f"Done. Val loss {validate():.3f}. Saved {OUT}")
