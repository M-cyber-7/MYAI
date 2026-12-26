import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import GPT, Config

TEMPERATURE = 0.7
TOP_K = 50
PENALTY = 0.2          # reduces repetition
MAX_NEW = 200
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = Tokenizer.from_file("tokenizer.json")
EOT = tok.token_to_id("<|endoftext|>")
USER = tok.token_to_id("<|user|>")
BOT = tok.token_to_id("<|assistant|>")

ck = torch.load("sft_final.pt", map_location="cpu", weights_only=True)
model = GPT(Config)
model.load_state_dict(ck["model"])
model.to(device).eval()
del ck

@torch.no_grad()
def reply(question):
    ids = [USER] + tok.encode(question).ids + [BOT]
    start = len(ids)
    for _ in range(MAX_NEW):
        x = torch.tensor([ids[-Config.block_size:]], device=device)
        logits = model(x)[0][0, -1].float()
        for t in set(ids[-64:]):
            logits[t] -= PENALTY if logits[t] > 0 else -PENALTY
        top, idx = torch.topk(logits / TEMPERATURE, TOP_K)
        next_id = idx[torch.multinomial(F.softmax(top, dim=-1), 1)].item()
        if next_id == EOT:          # the model finished its answer
            break
        ids.append(next_id)
    return tok.decode(ids[start:])

print("Type your question in English (empty line to quit)")
while True:
    q = input("\nYou: ")
    if not q:
        break
    a = reply(q)
    print("AI:", a)
    with open("chat_log.txt", "a", encoding="utf-8-sig") as f:
        f.write(f"You: {q}\nAI: {a}\n\n")
