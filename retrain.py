"""Réentraînement champion / challenger (TP5)."""

import json
import os
import sys
from datetime import datetime, timezone
import joblib
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
MIN_GAIN = 0.005  # le challenger doit battre le champion d'au moins 0,5 point de F1
FORCE = "--force" in sys.argv
TARGET_CANDIDATES = ["Exited", "exited", "Churn", "churn", "Attrition", "target"]
ID_LIKE = {"rownumber", "customerid", "customer_id", "surname", "id", "clientnum"}

CANDIDATES = {
    "logreg": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    ),
    "extra_trees": ExtraTreesClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    ),
    "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
    "hist_gb": HistGradientBoostingClassifier(
        class_weight="balanced",
        random_state=SEED,
    ),
}


def find_target(df):
    forced = os.getenv("TARGET_COLUMN")
    if forced:
        return forced
    for name in TARGET_CANDIDATES:
        if name in df.columns:
            return name
    return df.columns[-1]


def find_drop(df, target):
    """Colonnes sans valeur prédictive : identifiants, noms propres."""
    drop = []
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        is_text = not pd.api.types.is_numeric_dtype(s)
        if col.lower() in ID_LIKE or s.nunique() == len(df) or (is_text and s.nunique() > 50):
            drop.append(col)
    return drop


def to_binary(s):
    if s.dtype == object:
        return (
            s.astype(str)
            .str.strip()
            .str.lower()
            .isin(["1", "yes", "true", "y", "churned", "exited"])
            .astype(int)
        )
    return s.astype(int)


def load_base():
    return pd.read_csv("churn.csv")


def split_base(df):
    target = find_target(df)
    return train_test_split(
        df,
        test_size=0.2,
        random_state=SEED,
        stratify=to_binary(df[target]),
    )


def prepare(df, target, drop):
    y = to_binary(df[target])
    X = pd.get_dummies(df.drop(columns=[target] + drop)).astype(float)
    return X, y


def build_schema(df, target, drop):
    """Décrit chaque variable d'entrée avec laquelle l'interface construit son formulaire."""
    raw = df.drop(columns=[target] + drop)
    fields = []
    for col in raw.columns:
        s = raw[col]
        if not pd.api.types.is_numeric_dtype(s):
            fields.append(
                {
                    "name": col,
                    "type": "select",
                    "dtype": "str",
                    "options": sorted(s.dropna().astype(str).unique()),
                    "default": str(s.mode()[0]),
                }
            )
        elif s.nunique() <= 2:
            fields.append(
                {
                    "name": col,
                    "type": "select",
                    "dtype": "int",
                    "options": sorted(int(v) for v in s.dropna().unique()),
                    "default": int(s.mode()[0]),
                }
            )
        else:
            is_int = pd.api.types.is_integer_dtype(s)
            conv = int if is_int else float
            fields.append(
                {
                    "name": col,
                    "type": "number",
                    "dtype": "int" if is_int else "float",
                    "min": conv(s.min()),
                    "max": conv(s.max()),
                    "default": conv(s.median()),
                    "step": 1 if is_int else 0.01,
                }
            )
    return {"target": target, "fields": fields}


def main():
    base = load_base()
    target = find_target(base)
    drop = find_drop(base, target)
    print("cible", target, "| colonnes ignorées", drop)

    train_df, test_df = split_base(base)
    if os.path.exists("new_data.csv"):
        train_df = pd.concat([train_df, pd.read_csv("new_data.csv")], ignore_index=True)

    X_train, y_train = prepare(train_df, target, drop)
    X_test, y_test = prepare(test_df, target, drop)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    # 1) entraîner et évaluer tous les challengers
    scores = {}
    for name, model in CANDIDATES.items():
        model.fit(X_train, y_train)
        scores[name] = round(float(f1_score(y_test, model.predict(X_test))), 4)
        print(f"{name:20s} F1 = {scores[name]}")

    best = max(scores, key=scores.get)

    # 2) évaluer le champion actuel sur le MÊME jeu de test
    champion_f1 = None
    if os.path.exists("model.joblib") and os.path.exists("expected_columns.joblib"):
        champion = joblib.load("model.joblib")
        cols = list(joblib.load("expected_columns.joblib"))
        pred = champion.predict(X_test.reindex(columns=cols, fill_value=0))
        champion_f1 = round(float(f1_score(y_test, pred)), 4)
        print(f"champion actuel        F1 = {champion_f1}")

    # 3) décision : le challenger gagne s'il dépasse le champion d'au moins MIN_GAIN
    promote = FORCE or champion_f1 is None or scores[best] > champion_f1 + MIN_GAIN
    if promote:
        joblib.dump(CANDIDATES[best], "model.joblib", compress=3)
        joblib.dump(list(X_train.columns), "expected_columns.joblib")
        run = {
            "run_name": best,
            "f1": scores[best],
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_train": len(train_df),
            "previous_f1": champion_f1,
        }
        with open("best_run.json", "w", encoding="utf-8") as f:
            json.dump(run, f, indent=2)
        with open("feature_schema.json", "w", encoding="utf-8") as f:
            json.dump(build_schema(base, target, drop), f, indent=2, ensure_ascii=False)

    report = {
        "scores": scores,
        "best": best,
        "champion_f1": champion_f1,
        "promoted": promote,
    }
    with open("retrain_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("PROMU" if promote else "REFUSÉ: le champion reste en production")

    out = os.getenv("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"promoted={str(promote).lower()}\n")


if __name__ == "__main__":
    main()