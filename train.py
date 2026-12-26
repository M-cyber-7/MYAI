import math
import os
import signal
import time
import numpy as np
import torch
from model import GPT, Config

BLOCK = 512              # tokens per sample
MICRO_BATCH = 8         # samples per forward pass (lower if out of memory)
ACCUM = 16                # forward passes per weight update
STEP_TOKENS = BLOCK * MICRO_BATCH * ACCUM
TOTAL_STEPS = 2_000_000_000 // STEP_TOKENS
MAX_LR = 6e-4
WARMUP = 1000
SAVE_EVERY = 500
CKPT, PREV = "ckpt.pt", "ckpt_prev.pt"

device = "cuda"
torch.manual_seed(1337)
train_data = np.memmap("train.bin", dtype=np.uint16, mode="r")  # read from disk on demand
val_data = np.memmap("val.bin", dtype=np.uint16, mode="r")

def get_batch(data, rng):
    starts = rng.integers(0, len(data) - BLOCK - 1, size=MICRO_BATCH)
    x = np.stack([data[s:s + BLOCK].astype(np.int64) for s in starts])
    # Target is the same text shifted by one token
    y = np.stack([data[s + 1:s + 1 + BLOCK].astype(np.int64) for s in starts])
    x = torch.from_numpy(x).pin_memory().to(device, non_blocking=True)
    y = torch.from_numpy(y).pin_memory().to(device, non_blocking=True)
    return x, y

def get_lr(step):
    if step < WARMUP:                      # start slowly
        return MAX_LR * (step + 1) / WARMUP
    t = (step - WARMUP) / (TOTAL_STEPS - WARMUP)
    return MAX_LR * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))  # then decay

model = GPT(Config).to(device)
# Weight decay only on matrices, not on norm weights
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=MAX_LR, betas=(0.9, 0.95), fused=True)

step = 0
for path in (CKPT, PREV):
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"Resumed from {path} at step {step}")
        break

def save():
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step},
               "ckpt.tmp")
    if os.path.exists(CKPT):
        os.replace(CKPT, PREV)             # keep the previous copy
    os.replace("ckpt.tmp", CKPT)
    print(f"Saved checkpoint at step {step}")

stop = False
def on_ctrl_c(sig, frame):
    global stop
    stop = True
    print("\nStopping after this step...")
signal.signal(signal.SIGINT, on_ctrl_c)

def forward(x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x, y)[1]

@torch.no_grad()
def validate():
    model.eval()
    rng = np.random.default_rng(0)         # same samples every time
    loss = sum(forward(*get_batch(val_data, rng)).item() for _ in range(50)) / 50
    model.train()
    return loss
model.compile()  # compiles in place, checkpoint names stay the same
print(f"Total steps: {TOTAL_STEPS:,}")
t0, n = time.time(), 0

while step < TOTAL_STEPS and not stop:
    for group in opt.param_groups:
        group["lr"] = get_lr(step)

    # Seeded by step number, so resuming continues the same sequence
    rng = np.random.default_rng([1337, step])
    total = 0.0
    for _ in range(ACCUM):
        loss = forward(*get_batch(train_data, rng)) / ACCUM
        loss.backward()                    # gradients add up
        total += loss.detach()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid huge updates
    opt.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    n += 1

    if step % 10 == 0:
        speed = n * STEP_TOKENS / (time.time() - t0)
        eta = (TOTAL_STEPS - step) * STEP_TOKENS / speed / 3600
        print(f"step {step}/{TOTAL_STEPS} | loss {total.item():.3f} | "
              f"lr {get_lr(step):.2e} | {speed:,.0f} tok/s | ETA {eta:.1f} h")
        t0, n = time.time(), 0

    if step % SAVE_EVERY == 0:
        save()
        v = validate()
        print(f"Validation loss: {v:.3f}")
        with open("log.csv", "a") as f:
            f.write(f"{step},{total.item():.4f},{v:.4f}\n")
        t0, n = time.time(), 0             # don't count this pause in speed

save()