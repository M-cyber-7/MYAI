import time
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import GPT, Config

TEMPERATURE = 0.8      # higher = more random
TOP_K = 50             # choose only from the 50 most likely tokens
MAX_NEW = 80           # how many tokens to generate
LOG = "samples.txt"    # every prompt and answer is saved here

tok = Tokenizer.from_file("tokenizer.json")
EOT = tok.token_to_id("<|endoftext|>")

# Run on CPU so we don't disturb training on the GPU
ck = torch.load("ckpt.pt", map_location="cpu", weights_only=True)
STEP = ck["step"]
model = GPT(Config)
model.load_state_dict(ck["model"])
del ck                 # free RAM
model.eval()
print("Loaded step", STEP)

@torch.no_grad()
def generate(prompt):
    ids = tok.encode(prompt).ids
    start = len(ids)                         # where the answer begins
    for _ in range(MAX_NEW):
        x = torch.tensor([ids[-Config.block_size:]])
        logits = model(x)[0][0, -1] / TEMPERATURE
        top, idx = torch.topk(logits, TOP_K)
        probs = F.softmax(top, dim=-1)
        next_id = idx[torch.multinomial(probs, 1)].item()
        if next_id == EOT:
            break
        ids.append(next_id)
    return tok.decode(ids[start:])           # only the new text

def save_sample(prompt, answer):
    # "a" means append: old samples are never deleted
    with open(LOG, "a", encoding="utf-8-sig") as f:
        f.write(f"Step: {STEP} | {time.strftime('%Y-%m-%d %H:%M')} | "
                f"temperature={TEMPERATURE} top_k={TOP_K}\n")
        f.write(f"Q: {prompt}\n")
        f.write(f"A: {answer}\n")
        f.write("-" * 60 + "\n")

while True:
    prompt = input("\nPrompt (empty to quit): ")
    if not prompt:
        break
    answer = generate(prompt)
    print(answer)
    save_sample(prompt, answer)
    print(f"[saved to {LOG}]")