import time
import torch
from model import GPT

net = GPT().cuda()
net.compile()

for batch in (8, 16):
    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(0, 32000, (batch, 512), device="cuda")
    for i in range(35):
        if i == 5:                      # skip warmup and compile time
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net(x, x)[1]
        loss.backward()
        net.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    speed = 30 * x.numel() / (time.time() - t0)
    mem = torch.cuda.max_memory_reserved() / 1e9
    print(f"batch {batch}: {speed:,.0f} tok/s | memory {mem:.1f} GB")