"""
Pre-compute pipeline results on sample data.
Run once before launching the app so users see results instantly.

Usage:
    .venv\\Scripts\\python.exe scripts/precompute_sample.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.preprocess import clean_text
from src.sentiment import SentimentAnalyzer
from src.topic_model import TopicModeler

print("Loading sample data...")
df = pd.read_csv(ROOT / "data" / "raw" / "reviews_th.csv")
df["date"] = pd.to_datetime(df["date"])

print("Preprocessing text...")
df["clean_text"] = df["text"].apply(clean_text)

print("Running sentiment analysis...")
analyzer = SentimentAnalyzer(mode="lexicon")
results = analyzer.analyze_batch(df["clean_text"].tolist())
df["sentiment_label"] = [r[0] for r in results]
df["sentiment_score"] = [r[1] for r in results]

print("Running topic modeling...")
modeler = TopicModeler(save_path=str(ROOT / "models" / "bertopic_model"))
ids, labels, kws = modeler.fit_transform(df["clean_text"].tolist())
df["topic_id"] = ids
df["topic_label"] = labels
df["topic_keywords"] = kws

out_dir = ROOT / "data" / "processed"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "sample_results.csv"

df.to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"Done — saved {len(df):,} rows → {out_path}")
