import time
import torch
import torch.nn as nn
import model as M

def bench(name, fast):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net = M.GPT().cuda()
    if fast:
        net.cos, net.sin = net.cos.bfloat16(), net.sin.bfloat16()
    x = torch.randint(0, 32000, (8, 512), device="cuda")
    for i in range(35):
        if i == 5:                      # first 5 rounds are warmup
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net(x, x)[1]
        loss.backward()
        net.zero_grad(set_to_none=True)
    torch.cuda.synchronize()            # wait for the GPU to finish
    speed = 30 * x.numel() / (time.time() - t0)
    mem = torch.cuda.max_memory_allocated() / 1e9
    print(f"{name}: {speed:,.0f} tok/s | peak memory {mem:.1f} GB")

bench("old", fast=False)

# Swap in the new versions (in memory only)
M.RMSNorm = lambda dim: nn.RMSNorm(dim, eps=1e-5)
bench("new", fast=True)