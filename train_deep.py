import argparse
from collections import Counter
import json
import random
import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluate import save_result
from prepare import DATA, RESULTS

BERT_ID = "google-bert/bert-base-uncased"
BERT_REV = "86b5e0934494bd15c9632b12f734a8a67f723594"
TOKEN = re.compile(r"\b\w+\b")


class TextCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(128, 128, k) for k in (3, 4, 5)])
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(384, 3))

    def forward(self, input_ids):
        x = self.embedding(input_ids).transpose(1, 2)
        pooled = [conv(x).relu().amax(dim=2) for conv in self.convs]
        return self.head(torch.cat(pooled, dim=1))


def tokens(text):
    return TOKEN.findall(text.lower())


def make_model(name, train, folder):
    if name == "textcnn":
        counts = Counter()
        for text in train.text:
            counts.update(tokens(text))
        vocab = {word: i + 2 for i, (word, _) in enumerate(counts.most_common(49998))}
        (folder / "vocab.json").write_text(json.dumps(vocab))

        def encode(texts):
            ids = torch.zeros((len(texts), 200), dtype=torch.long)
            for i, text in enumerate(texts):
                row = [vocab.get(word, 1) for word in tokens(text)[:200]]
                ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
            return {"input_ids": ids}

        return TextCNN(len(vocab) + 2), encode

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    local = DATA / "bert-base-uncased"
    source = str(local) if (local / "model.safetensors").is_file() else BERT_ID
    tokenizer = AutoTokenizer.from_pretrained(source, revision=BERT_REV)
    model = AutoModelForSequenceClassification.from_pretrained(source, revision=BERT_REV, num_labels=3)

    def encode(texts):
        return tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")

    return model, encode


def run(args):
    device = torch.device(args.device)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check your NVIDIA driver and CUDA-enabled PyTorch installation.")
        torch.cuda.manual_seed_all(42)
    data = pd.read_parquet(DATA / "reviews.parquet")
    parts = []
    for split, n in [("train", 96), ("val", 36), ("test", 36)]:
        part = data.loc[data.split.eq(split)]
        if args.smoke:
            part, _ = train_test_split(part, train_size=n, stratify=part.label, random_state=42)
        parts.append(part)
    train, val, test = parts
    bert = args.model == "bert"
    batch = args.batch_size or (32 if bert else 512)
    epochs = args.epochs or (3 if bert else 5)
    if args.smoke:
        batch, epochs = min(batch, 8), 1
    folder = RESULTS / ("smoke" if args.smoke else "full") / args.model
    folder.mkdir(parents=True, exist_ok=True)
    model, encode = make_model(args.model, train, folder)
    model.to(device)

    def collate(rows):
        texts, labels = zip(*rows)
        return encode(list(texts)), torch.tensor(labels)

    def loader(part, shuffle):
        return DataLoader(list(zip(part.text, part.label)), batch_size=batch, shuffle=shuffle, collate_fn=collate)

    train_batches = loader(train, True)
    val_batches = loader(val, False)
    test_batches = loader(test, False)
    weights = len(train) / (3 * np.bincount(train.label, minlength=3))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    scheduler = None
    if bert:
        from transformers import get_linear_schedule_with_warmup
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        total = len(train_batches) * epochs
        scheduler = get_linear_schedule_with_warmup(opt, round(total * 0.1), total)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
    amp = bert and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def forward(features):
        with torch.autocast(device_type=device.type, enabled=amp):
            out = model(**{key: value.to(device) for key, value in features.items()})
            return out.logits if bert else out

    @torch.inference_mode()
    def predict(batches):
        model.eval()
        return torch.cat([forward(features).argmax(dim=1).cpu() for features, _ in batches]).numpy()

    best, best_epoch = -1.0, 0
    history = []
    checkpoint = folder / "best.pt"
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for i, (features, labels) in enumerate(train_batches, 1):
            opt.zero_grad(set_to_none=True)
            logits = forward(features)
            loss = loss_fn(logits.float(), labels.to(device))
            scaler.scale(loss).backward()
            if bert:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prev_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scheduler is not None and scaler.get_scale() >= prev_scale:
                scheduler.step()
            if i % 500 == 0:
                print(f"epoch {epoch} batch {i}/{len(train_batches)} loss {loss.item():.4f}", flush=True)
        score = f1_score(val.label, predict(val_batches), average="macro", labels=[0, 1, 2], zero_division=0)
        history.append(score)
        print(f"epoch {epoch}: validation Macro-F1 {score:.4f}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            temp = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(checkpoint)
        elif epoch - best_epoch >= 2:
            break
    fit_seconds = time.perf_counter() - start
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    start = time.perf_counter()
    pred = predict(test_batches)
    save_result(args.model, test, pred, fit_seconds, time.perf_counter() - start, smoke=args.smoke,
                device=str(device), batch_size=batch, train_count=len(train), val_count=len(val),
                best_epoch=best_epoch, validation_macro_f1=history, cuda_amp=amp, seed=42)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["textcnn", "bert"])
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    if any(v is not None and v < 1 for v in (args.batch_size, args.epochs)):
        parser.error("Batch size and epochs must be positive")
    run(args)
