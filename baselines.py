import argparse
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from prepare import DATA
from evaluate import save_result

MODELS = ["vader", "cnb", "lr", "svm", "lightgbm"]


def run(names):
    df = pd.read_parquet(DATA / "reviews.parquet")
    train, test = (df.loc[df.split.eq(s)] for s in ["train", "test"])
    if "vader" in names:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()
        start = time.perf_counter()
        compound = test.text.map(lambda text: analyzer.polarity_scores(text)["compound"])
        pred = np.select([compound <= -0.10, compound >= 0.50], [0, 2], default=1)
        save_result("vader", test, pred, None, time.perf_counter() - start)
    if not set(names).difference(["vader"]):
        return
    start = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, min_df=5, sublinear_tf=True)
    x = vec.fit_transform(train.text)
    vectorizer_fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    xt = vec.transform(test.text)
    transform_seconds = time.perf_counter() - start
    models = {"cnb": ComplementNB(), "lr": LogisticRegression(class_weight="balanced", max_iter=1000),
              "svm": LinearSVC(class_weight="balanced", random_state=42)}
    if "lightgbm" in names:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = LGBMClassifier(n_estimators=250, learning_rate=0.08, num_leaves=63,
                                             random_state=42, n_jobs=6, verbosity=-1)
    for name, model in models.items():
        if name not in names:
            continue
        print("Fitting", name, flush=True)
        start = time.perf_counter()
        model.fit(x, train.label)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        pred = model.predict(xt)
        predict_seconds = time.perf_counter() - start
        save_result(name, test, pred, fit_seconds + vectorizer_fit_seconds, predict_seconds + transform_seconds,
                    vectorizer_fit_seconds=vectorizer_fit_seconds, transform_seconds=transform_seconds,
                    classifier_fit_seconds=fit_seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", help=" ".join(MODELS))
    args = parser.parse_args()
    if set(args.models) - set(MODELS):
        parser.error("Unknown model")
    run(args.models or MODELS)
