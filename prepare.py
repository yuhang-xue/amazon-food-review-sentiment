from pathlib import Path
import hashlib
import html
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent / "data"
RESULTS = DATA.parent / "results"
TAG = re.compile(r"<[^>]+>")
URL = re.compile(r"https?://\S+|www\.\S+", re.I)


def clean(text):
    text = TAG.sub(" ", html.unescape(text))
    text = URL.sub(" ", text).replace("\x00", " ")
    return " ".join(text.split())


def prepare():
    csv = DATA / "Reviews.csv"
    with csv.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    frame = pd.read_csv(csv)
    counts = {"raw": len(frame), "sha256": digest}
    frame = frame.dropna()
    counts["after_dropna"] = len(frame)
    frame = frame.loc[frame.HelpfulnessNumerator <= frame.HelpfulnessDenominator].copy()
    counts["after_helpfulness"] = len(frame)
    frame["body"] = frame.Text.map(clean)
    frame["text"] = (frame.Summary.map(clean) + " " + frame.body).str.strip()
    frame = frame.loc[frame.text.ne("")].drop_duplicates(["ProductId", "UserId", "body"])
    frame = frame.assign(label=np.select([frame.Score <= 2, frame.Score == 3], [0, 1], default=2))
    frame = frame[["Id", "text", "label"]].reset_index(drop=True)
    train, temp = train_test_split(frame.index, test_size=0.2, random_state=42, stratify=frame.label)
    val, test = train_test_split(temp, test_size=0.5, random_state=42, stratify=frame.label.iloc[temp])
    parts = []
    for name, idx in [("train", train), ("val", val), ("test", test)]:
        parts.append(frame.iloc[idx].assign(split=name))
    final = pd.concat(parts, ignore_index=True)
    counts["clean"] = len(final)
    counts["splits"] = final.split.value_counts().to_dict()
    counts["class_counts"] = final.label.value_counts().sort_index().to_dict()
    train_text = set(final.loc[final.split == "train", "text"])
    counts["test_rows_with_exact_train_text"] = int(final.loc[final.split == "test", "text"].isin(train_text).sum())
    final.to_parquet(DATA / "reviews.parquet", index=False)
    final[["Id", "split", "label"]].to_csv(DATA / "split_ids.csv.gz", index=False)
    RESULTS.mkdir(exist_ok=True)
    report = json.dumps(counts, indent=2)
    (RESULTS / "data.json").write_text(report)
    print(report)


if __name__ == "__main__":
    prepare()
