import torch
import torch.nn as nn
import torch.nn.functional as F

class Config:
    vocab_size = 32_000
    dim = 896          # size of each token vector
    n_layers = 13      # number of transformer blocks
    n_heads = 14       # 896 / 14 = 64 per head
    hidden = 2304      # MLP inner size
    block_size = 1024  # max context length

def RMSNorm(dim):
    # Built-in PyTorch version, same "weight" name as before
    return nn.RMSNorm(dim, eps=1e-5)

def apply_rope(x, cos, sin):
    # Rotate pairs of values by an angle that depends on position
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1).type_as(x)

class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_heads = c.n_heads
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        # Query: what I look for. Key: what I offer. Value: my content.
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v)]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # is_causal: a token cannot see future tokens
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, C))

class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Linear(c.dim, c.hidden, bias=False)
        self.up = nn.Linear(c.dim, c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x):
        # SwiGLU: the gate decides how much of each value passes
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = RMSNorm(c.dim)
        self.attn = Attention(c)
        self.norm2 = RMSNorm(c.dim)
        self.mlp = MLP(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, c=Config):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab_size, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.dim)
        self.head = nn.Linear(c.dim, c.vocab_size, bias=False)
        self.apply(self._init)
        # Smaller init for layers that add into the residual stream
        for name, p in self.named_parameters():
            if name.endswith(("attn.out.weight", "mlp.down.weight")):
                nn.init.normal_(p, std=0.02 / (2 * c.n_layers) ** 0.5)
        # Weight tying: input and output share one table (saves ~29M params)
        self.head.weight = self.embed.weight

        # Precompute RoPE angles
        head_dim = c.dim // c.n_heads
        freqs = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        angles = torch.outer(torch.arange(c.block_size).float(), freqs)
        self.register_buffer("cos", angles.cos().bfloat16(), persistent=False)
        self.register_buffer("sin", angles.sin().bfloat16(), persistent=False)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, targets=None):
        T = ids.shape[1]
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x, self.cos[:T], self.sin[:T])
        logits = self.head(self.norm(x))  # a score for every token
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPT().to(device)
    print("Device:", device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    ids = torch.randint(0, Config.vocab_size, (2, 128), device=device)
    logits, loss = model(ids, ids)
    print("Output shape:", tuple(logits.shape))
    print("Loss:", loss.item())