"""SVM 初筛 + BERT 复核的级联方案评估。

思路：SVM 只放行「判为好评且间隔足够大」的样本，其余全部转交 BERT 精判。
扫描放行阈值，报告路由比例、分类指标与折算后的单条延迟。

用法：
    python cascade.py             # 只跑完整测试集
    python cascade.py --dedup     # 额外报告剔除训练集重复样本后的结果
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.svm import LinearSVC

from prepare import DATA, RESULTS

OUT = RESULTS / "cascade"
LABELS = [0, 1, 2]
QUANTILES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]


def metrics(y, yhat):
    p, r, f, _ = precision_recall_fscore_support(y, yhat, labels=LABELS, zero_division=0)
    return {
        "accuracy": accuracy_score(y, yhat),
        "macro_f1": f1_score(y, yhat, labels=LABELS, average="macro", zero_division=0),
        "negative_precision": p[0], "negative_recall": r[0], "negative_f1": f[0],
        "neutral_f1": f[1],
    }


def fit_svm(train, test):
    start = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, min_df=5, sublinear_tf=True)
    x = vec.fit_transform(train.text)
    model = LinearSVC(class_weight="balanced", random_state=42)
    model.fit(x, train.label)
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    xt = vec.transform(test.text)
    svm_pred = model.predict(xt)
    svm_scores = model.decision_function(xt)
    predict_seconds = time.perf_counter() - start

    ordered = np.sort(svm_scores, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    return {
        "pred": svm_pred, "margin": margin,
        "fit_seconds": fit_seconds,
        "ms_per_review": predict_seconds * 1000 / len(test),
    }


def sweep(test, svm_pred, margin, bert_pred, ms_svm, ms_bert):
    """按 margin 分位数放行常规好评，其余转 BERT。"""
    positive = svm_pred == 2
    rows = []
    for q in QUANTILES:
        threshold = np.quantile(margin[positive], q) if positive.any() else np.inf
        keep = positive & (margin >= threshold)
        final = np.where(keep, svm_pred, bert_pred)
        routed = 1 - keep.mean()
        row = {"quantile": q, "threshold": float(threshold), "svm_keep_rate": float(keep.mean()),
               "bert_route_rate": float(routed), "ms_per_review": ms_svm + routed * ms_bert}
        row.update(metrics(test.label.values, final))
        rows.append(row)
    return pd.DataFrame(rows)


def pick(frame, bert_row, tolerance=0.002):
    """在负面 F1 不劣于 BERT 单跑 tolerance 以内的前提下，取路由比例最小的一点。"""
    target = bert_row["negative_f1"] - tolerance
    ok = frame[frame.negative_f1 >= target]
    return ok.sort_values("bert_route_rate").iloc[0] if len(ok) else frame.iloc[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dedup", action="store_true", help="额外报告剔除重复样本后的结果")
    args = parser.parse_args()

    df = pd.read_parquet(DATA / "reviews.parquet")
    train = df.loc[df.split.eq("train")]
    test = df.loc[df.split.eq("test")].reset_index(drop=True)

    bert = pd.read_csv(RESULTS / "full" / "bert" / "predictions.csv.gz")[["Id", "prediction"]]
    bert = bert.rename(columns={"prediction": "bert"})
    test = test.merge(bert, on="Id", how="left", validate="one_to_one")
    missing = test.bert.isna().sum()
    if missing:
        raise SystemExit(f"BERT 预测缺失 {missing} 条，先跑 train_deep.py bert")

    print("拟合 TF-IDF + LinearSVC ...", flush=True)
    svm = fit_svm(train, test)
    bert_metrics = json.loads((RESULTS / "full" / "bert" / "metrics.json").read_text())
    ms_bert = bert_metrics["batch_ms_per_review"]

    OUT.mkdir(parents=True, exist_ok=True)
    report = {"svm_ms_per_review": svm["ms_per_review"], "bert_ms_per_review": ms_bert,
              "svm_fit_seconds": svm["fit_seconds"], "full_test": {}, "dedup_test": {}}

    subsets = {"full_test": np.ones(len(test), dtype=bool)}
    if args.dedup:
        train_text = set(train.text)
        subsets["dedup_test"] = ~test.text.isin(train_text).values

    for name, mask in subsets.items():
        part = test[mask].reset_index(drop=True)
        frame = sweep(part, svm["pred"][mask], svm["margin"][mask], part.bert.values, svm["ms_per_review"], ms_bert)

        svm_only = metrics(part.label.values, svm["pred"][mask])
        bert_only = metrics(part.label.values, part.bert.values)
        chosen = pick(frame, bert_only)

        frame.to_csv(OUT / f"sweep_{name}.csv", index=False)
        report[name] = {
            "n": int(mask.sum()),
            "svm_only": {**svm_only, "ms_per_review": svm["ms_per_review"]},
            "bert_only": {**bert_only, "ms_per_review": ms_bert},
            "cascade": chosen.to_dict(),
            "speedup_vs_bert": ms_bert / chosen["ms_per_review"],
        }

        print(f"\n== {name} (n={mask.sum()}) ==")
        for label, row in [("SVM 单跑", report[name]["svm_only"]), ("BERT 单跑", report[name]["bert_only"])]:
            print(f"  {label:8s} acc={row['accuracy']:.4f} macroF1={row['macro_f1']:.4f} "
                  f"负面F1={row['negative_f1']:.4f} {row['ms_per_review']:.4f}ms")
        c = report[name]["cascade"]
        print(f"  {'级联':8s} acc={c['accuracy']:.4f} macroF1={c['macro_f1']:.4f} "
              f"负面F1={c['negative_f1']:.4f} {c['ms_per_review']:.4f}ms "
              f"(BERT 路由 {c['bert_route_rate']:.1%}, 提速 {report[name]['speedup_vs_bert']:.1f}x)")

    (OUT / "cascade.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n结果写入 {OUT}")


if __name__ == "__main__":
    main()
