import glob
import json
import os
import time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

TARGET = 2_000_000_000   # training tokens we want
STATE = "prepare_state.json"

tok = Tokenizer.from_file("tokenizer.json")
EOT = tok.token_to_id("<|endoftext|>")  # marks the end of each document
files = sorted(glob.glob("*.parquet"))

# Load previous progress, or start from zero
state = {"file": 0, "group": 0, "train": 0, "val": 0}
if os.path.exists(STATE):
    with open(STATE) as f:
        state = json.load(f)
    print("Resuming:", state)

def open_bin(path, n_tokens):
    """Open a .bin file and cut off anything written after the last save."""
    size = n_tokens * 2  # 2 bytes per token
    if n_tokens and (not os.path.exists(path) or os.path.getsize(path) < size):
        raise SystemExit(f"{path} is missing data. Delete {STATE} and restart")
    f = open(path, "r+b" if os.path.exists(path) else "w+b")
    f.truncate(size)
    f.seek(size)
    return f

train_f = open_bin("train.bin", state["train"])
val_f = open_bin("val.bin", state["val"])

start_time = time.time()
start_tokens = state["train"]

try:
    while state["file"] < len(files) and state["train"] < TARGET:
        pf = pq.ParquetFile(files[state["file"]])

        while state["group"] < pf.num_row_groups and state["train"] < TARGET:
            texts = pf.read_row_group(state["group"], columns=["text"]).column("text").to_pylist()
            train_count = val_count = 0

            # Encode 1000 texts at a time to keep RAM low
            for i in range(0, len(texts), 1000):
                encoded = tok.encode_batch(texts[i:i + 1000])
                train_ids, val_ids = [], []
                for j, enc in enumerate(encoded):
                    # Every 1000th document goes to validation
                    out = val_ids if (i + j) % 1000 == 0 else train_ids
                    out.extend(enc.ids)
                    out.append(EOT)
                np.array(train_ids, dtype=np.uint16).tofile(train_f)
                np.array(val_ids, dtype=np.uint16).tofile(val_f)
                train_count += len(train_ids)
                val_count += len(val_ids)

            # Make sure data is on disk BEFORE saving progress
            for f in (train_f, val_f):
                f.flush()
                os.fsync(f.fileno())

            state["train"] += train_count
            state["val"] += val_count
            state["group"] += 1
            with open(STATE + ".tmp", "w") as f:
                json.dump(state, f)
            os.replace(STATE + ".tmp", STATE)

            speed = (state["train"] - start_tokens) / (time.time() - start_time)
            eta = max(0, TARGET - state["train"]) / speed / 60
            print(f"file {state['file'] + 1}/{len(files)} group {state['group']}/{pf.num_row_groups} | "
                  f"{state['train'] / 1e9:.3f}B tokens | {speed:,.0f} tok/s | ETA {eta:.0f} min")

        # Move to the next file only if this one is fully done
        if state["group"] >= pf.num_row_groups:
            state["file"] += 1
            state["group"] = 0

    print(f"Done. train={state['train']:,} val={state['val']:,}")
except KeyboardInterrupt:
    print("\nStopped. Run the script again to continue.")
finally:
    train_f.close()
    val_f.close()