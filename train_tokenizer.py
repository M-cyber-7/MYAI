import glob
import os
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

OUT = "tokenizer.json"

def sample_texts(total=100_000):
    """Take a sample spread across all files, not just the beginning."""
    files = sorted(glob.glob("*.parquet"))
    if not files:
        raise SystemExit("No parquet files found in this folder")
    for path in files:
        print("Reading", path)
        f = pq.ParquetFile(path)
        # How many texts to take from each row group (chunk of the file)
        per_group = max(1, total // len(files) // f.num_row_groups)
        for i in range(f.num_row_groups):
            col = f.read_row_group(i, columns=["text"]).column("text")
            yield from col.slice(0, per_group).to_pylist()

if os.path.exists(OUT):
    print("Tokenizer already exists, skipping training")
else:
    tok = Tokenizer(models.BPE())
    # Work on bytes, so any language or symbol can be represented
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=32_000,
        # Special tokens: end of text, user turn, assistant turn
        special_tokens=["<|endoftext|>", "<|user|>", "<|assistant|>"],
        # Make sure all 256 byte symbols are in the vocabulary
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(sample_texts(), trainer=trainer)

    # Save to a temp file first, then rename (avoids a half-written file)
    tok.save(OUT + ".tmp")
    os.replace(OUT + ".tmp", OUT)
    print("Saved", OUT)

# Quick test
tok = Tokenizer.from_file(OUT)
text = "Hello, I am learning to build AI."
enc = tok.encode(text)
print("Vocab size:", tok.get_vocab_size())
print("IDs:", enc.ids)
print("Pieces:", [tok.decode([i]) for i in enc.ids])
print("Decoded:", tok.decode(enc.ids))