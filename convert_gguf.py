import json
import sys
import numpy as np
import torch
import gguf
from tokenizers import Tokenizer
from model import Config as C

SRC = sys.argv[1] if len(sys.argv) > 1 else "sft_final.pt"
OUT = "mymodel-150m-f16.gguf"
CONTEXT = 512        # the model was only trained on 512 tokens

sd = torch.load(SRC, map_location="cpu", weights_only=True)["model"]

def permute(w):
    # llama.cpp stores the q and k rows in a different order (for RoPE)
    head = w.shape[0] // C.n_heads
    return w.reshape(C.n_heads, 2, head // 2, -1).swapaxes(1, 2).reshape(w.shape)

def arr(t, half=True):
    a = t.float().contiguous().numpy()
    # big matrices as float16, small norm weights as float32
    return a.astype(np.float16) if half else a.astype(np.float32)

w = gguf.GGUFWriter(OUT, "llama")
w.add_name("MyModel 150M")
w.add_vocab_size(C.vocab_size)
w.add_context_length(CONTEXT)
w.add_embedding_length(C.dim)
w.add_block_count(C.n_layers)
w.add_feed_forward_length(C.hidden)
w.add_head_count(C.n_heads)
w.add_head_count_kv(C.n_heads)
w.add_rope_dimension_count(C.dim // C.n_heads)
w.add_rope_freq_base(10000.0)
w.add_layer_norm_rms_eps(1e-5)
w.add_file_type(1)   # 1 = mostly F16

# Tokenizer (byte-level BPE, same style as GPT-2)
tok = Tokenizer.from_file("tokenizer.json")
with open("tokenizer.json", encoding="utf-8") as f:
    merges = json.load(f)["model"]["merges"]
merges = [m if isinstance(m, str) else " ".join(m) for m in merges]
vocab = tok.get_vocab(with_added_tokens=True)
tokens = [f"<unused{i}>" for i in range(C.vocab_size)]
for text, i in vocab.items():
    tokens[i] = text
special = [tok.token_to_id(s) for s in ("<|endoftext|>", "<|user|>", "<|assistant|>")]
types = [gguf.TokenType.CONTROL if i in special else gguf.TokenType.NORMAL
         for i in range(C.vocab_size)]

w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("gpt-2")
w.add_token_list(tokens)
w.add_token_types(types)
w.add_token_merges(merges)
w.add_bos_token_id(special[0])
w.add_eos_token_id(special[0])
w.add_add_bos_token(False)
w.add_chat_template(
    "{% for m in messages %}"
    "{% if m['role'] == 'user' %}<|user|>{{ m['content'] }}<|assistant|>"
    "{% elif m['role'] == 'assistant' %}{{ m['content'] }}<|endoftext|>"
    "{% endif %}{% endfor %}")

# Weights: rename to llama.cpp names
w.add_tensor("token_embd.weight", arr(sd["embed.weight"]))
w.add_tensor("output_norm.weight", arr(sd["norm.weight"], half=False))
for i in range(C.n_layers):
    p, g = f"blocks.{i}.", f"blk.{i}."
    q, k, v = sd[p + "attn.qkv.weight"].chunk(3, dim=0)   # split the joined matrix
    w.add_tensor(g + "attn_norm.weight", arr(sd[p + "norm1.weight"], half=False))
    w.add_tensor(g + "attn_q.weight", arr(permute(q.contiguous())))
    w.add_tensor(g + "attn_k.weight", arr(permute(k.contiguous())))
    w.add_tensor(g + "attn_v.weight", arr(v))
    w.add_tensor(g + "attn_output.weight", arr(sd[p + "attn.out.weight"]))
    w.add_tensor(g + "ffn_norm.weight", arr(sd[p + "norm2.weight"], half=False))
    w.add_tensor(g + "ffn_gate.weight", arr(sd[p + "mlp.gate.weight"]))
    w.add_tensor(g + "ffn_up.weight", arr(sd[p + "mlp.up.weight"]))
    w.add_tensor(g + "ffn_down.weight", arr(sd[p + "mlp.down.weight"]))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("Saved", OUT)
