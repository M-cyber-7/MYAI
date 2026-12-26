import time
import torch
from model import GPT

def bench(name, compile_it):
    net = GPT().cuda()
    if compile_it:
        net.compile()
    x = torch.randint(0, 32000, (8, 512), device="cuda")
    for i in range(35):
        if i == 5:                      # skip warmup and compile time
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net(x, x)[1]
        loss.backward()
        net.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"{name}: {30 * x.numel() / (time.time() - t0):,.0f} tok/s")

bench("normal", False)
bench("compiled", True)