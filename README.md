# MyModel 150M

A 150M-parameter English language model trained from scratch on a single RTX 3060 (12GB), as a learning project.

**For learning and research only. Non-commercial.**

## Model

| Item | Value |
|---|---|
| Parameters | 150,953,600 |
| Architecture | Llama-style: 13 layers, dim 896, 14 heads, SwiGLU, RoPE, RMSNorm |
| Tokenizer | Byte-level BPE, 32,000 tokens |
| Context length | 512 tokens |
| Language | English |

## Training

| Stage | Data | Result |
|---|---|---|
| Pretraining | 2B tokens of web text (SOURCE: add your dataset name and link) | val loss 3.156 |
| Instruction tuning | Alpaca (cleaned), 50,304 examples, 3 epochs | val loss 1.815 |

## Downloads (see Releases)

- `Mymodel-150m-f16.gguf`: chat model for llama.cpp / LM Studio
- `sft_final.pt`: chat model for PyTorch
- `base_model.pt`: pretrained model before instruction tuning

## Run

```bash
llama-cli -m Mymodel-150m-f16.gguf --jinja --temp 0.7 --repeat-penalty 1.1 -c 512
```

Or with PyTorch (put `sft_final.pt` next to the code):

```bash
pip install torch tokenizers
python chat.py
```

## Files

- `train_tokenizer.py`, `prepare_data.py`: tokenizer and data preparation
- `model.py`, `train.py`: model and pretraining (resumable)
- `sft.py`, `chat.py`: instruction tuning and chat
- `convert_gguf.py`: GGUF export

## Notes

- `train_tokenizer.py`: use `pip install "tokenizers<1"`
- `sft.py`: rename `base_model.pt` to `base_final.pt` first
- `train.py`: on Windows, `model.compile()` needs triton-windows and CUDA Toolkit; delete that line if you don't have them
- PyTorch 2.4 or newer is required (`model.py` uses `nn.RMSNorm`)

## Limitations

- It often states wrong facts with confidence, and is weak at math and reasoning.
- It was trained on single question/answer pairs, not long conversations.
- Trained on web text, so it may produce offensive, biased or personal content.

Example: asked "What is water?", it answered that water is an element with the symbol H, which is wrong.

## Data licenses

Check the license of each dataset before reusing the weights. Alpaca: https://github.com/tatsu-lab/stanford_alpaca
