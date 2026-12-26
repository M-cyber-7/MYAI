import glob
import pyarrow.parquet as pq

total_tokens = 0

for path in sorted(glob.glob("*.parquet")):
    f = pq.ParquetFile(path)
    rows = f.metadata.num_rows

    # نقرأ عينة صغيرة فقط عشان ما تمتلي الذاكرة
    batch = next(f.iter_batches(batch_size=1000, columns=["text"]))
    texts = batch.column("text").to_pylist()

    avg_chars = sum(len(t) for t in texts) / len(texts)
    est = rows * avg_chars / 4  # تقريباً 4 أحرف = توكن (للإنجليزي)
    total_tokens += est

    print(f"{path}: {rows:,} نص، حوالي {est/1e9:.2f} مليار توكن")
    print("مثال:", texts[0][:300])
    print("-" * 40)

print(f"المجموع التقريبي: {total_tokens/1e9:.2f} مليار توكن")