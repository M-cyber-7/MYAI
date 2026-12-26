import io
import time
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import GPT, Config

PROMPTS = ["See the world", "Do you Breath", "Water is"]
TEMPERATURE = 0.8
TOP_K = 50
MAX_NEW = 80
SEED = 42              # same random choices every run, for fair comparison
LOG = "samples.txt"

tok = Tokenizer.from_file("tokenizer.json")
EOT = tok.token_to_id("<|endoftext|>")

# Read the file quickly and close it, so training can replace it safely
with open("ckpt.pt", "rb") as f:
    data = io.BytesIO(f.read())
ck = torch.load(data, map_location="cpu", weights_only=True)
step = ck["step"]
model = GPT(Config)
model.load_state_dict(ck["model"])
del ck, data           # free RAM
model.eval()
print("Loaded step", step)

@torch.no_grad()
def generate(prompt):
    torch.manual_seed(SEED)
    ids = tok.encode(prompt).ids
    start = len(ids)
    for _ in range(MAX_NEW):
        x = torch.tensor([ids[-Config.block_size:]])
        logits = model(x)[0][0, -1] / TEMPERATURE
        top, idx = torch.topk(logits, TOP_K)
        next_id = idx[torch.multinomial(F.softmax(top, dim=-1), 1)].item()
        if next_id == EOT:
            break
        ids.append(next_id)
    return tok.decode(ids[start:])

with open(LOG, "a", encoding="utf-8-sig") as f:
    f.write(f"===== Step {step} | {time.strftime('%Y-%m-%d %H:%M')} =====\n")
    for prompt in PROMPTS:
        answer = generate(prompt)
        print(f"\nQ: {prompt}\nA: {answer}")
        f.write(f"Q: {prompt}\nA: {answer}\n\n")
        f.flush()      # write now, in case you stop the script

print(f"\nSaved to {LOG}")