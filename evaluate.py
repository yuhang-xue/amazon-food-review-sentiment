import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from prepare import RESULTS

PAPER = {
    "vader": (0.7997, 0.5319), "cnb": (0.8266, 0.6175), "lr": (0.7312, 0.6172),
    "svm": (0.8786, 0.7276), "lightgbm": (0.9000, 0.7343),
    "textcnn": (0.8618, 0.7448), "bert": (0.9400, 0.8479),
}


def save_result(name, test, pred, fit_seconds, predict_seconds, *, smoke=False, **details):
    folder = RESULTS / ("smoke" if smoke else "full") / name
    folder.mkdir(parents=True, exist_ok=True)
    scores = {
        "model": name, "smoke": smoke, "test_count": len(test),
        "accuracy": accuracy_score(test.label, pred),
        "macro_f1": f1_score(test.label, pred, labels=[0, 1, 2], average="macro", zero_division=0),
        "fit_seconds": fit_seconds, "batch_ms_per_review": predict_seconds * 1000 / len(test),
        "classes": classification_report(test.label, pred, labels=[0, 1, 2], output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(test.label, pred, labels=[0, 1, 2]).tolist(),
        **details,
    }
    if not smoke:
        acc, f1 = PAPER[name]
        scores.update(paper_accuracy=acc, paper_macro_f1=f1,
                      delta_accuracy=scores["accuracy"] - acc, delta_macro_f1=scores["macro_f1"] - f1)
    out = test[["Id", "label"]].assign(prediction=np.asarray(pred))
    out.to_csv(folder / "predictions.csv.gz", index=False)
    if name == "svm":
        lengths = test.text.str.split().str.len()
        bins = pd.cut(lengths, bins=[0, 30, 80, 200, np.inf])
        groups = out.assign(length_bin=bins, correct=out.label.eq(out.prediction)).groupby("length_bin", observed=True)
        groups.correct.agg(["size", "mean"]).to_csv(folder / "length_accuracy.csv")
    (folder / "metrics.json").write_text(json.dumps(scores, indent=2))
    print(name, "Accuracy", round(scores["accuracy"], 4), "Macro-F1", round(scores["macro_f1"], 4), flush=True)
