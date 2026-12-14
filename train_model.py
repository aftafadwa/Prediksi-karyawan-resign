"""
Melatih ulang model dan membuat file pendukung aplikasi.

Jalankan:  python train_model.py
Hasil   :  model/model_resign.pkl  dan  model/meta.json

Pipeline dan parameter SAMA dengan notebook Part 2 (Logistic Regression tuned:
C=0.1, penalty=l1, class_weight=balanced). Kegunaan: membuat model yang cocok
dengan versi scikit-learn di komputermu jika model dari Colab tidak bisa dimuat.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
BASE = Path(__file__).resolve().parent
CSV = BASE / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"

df = pd.read_csv(CSV)
df = df.drop(columns=["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"])
df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})
X, y = df.drop(columns="Attrition"), df["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

kolom_angka = X_train.select_dtypes(include="number").columns.tolist()
kolom_teks = X_train.select_dtypes(exclude="number").columns.tolist()

model = Pipeline([
    ("prep", ColumnTransformer([
        ("num", StandardScaler(), kolom_angka),
        ("cat", OneHotEncoder(handle_unknown="ignore"), kolom_teks),
    ])),
    ("clf", LogisticRegression(C=0.1, penalty="l1", solver="liblinear",
                               class_weight="balanced", max_iter=2000,
                               random_state=RANDOM_STATE)),
])
model.fit(X_train, y_train)

pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
metrik = {
    "Accuracy": round(accuracy_score(y_test, pred), 3),
    "Precision": round(precision_score(y_test, pred), 3),
    "Recall": round(recall_score(y_test, pred), 3),
    "F1": round(f1_score(y_test, pred), 3),
    "ROC-AUC": round(roc_auc_score(y_test, prob), 3),
}
print("Metrik data uji:", metrik)

defaults = {}
for c in X_train.columns:
    if c in kolom_angka:
        defaults[c] = int(X_train[c].median())
    else:
        defaults[c] = str(X_train[c].mode()[0])

meta = {
    "model": "Logistic Regression (tuned)",
    "columns": X_train.columns.tolist(),
    "defaults": defaults,
    "categories": {c: sorted(X[c].unique().tolist()) for c in kolom_teks},
    "ranges": {c: [int(X[c].min()), int(X[c].max())] for c in kolom_angka},
    "metrics": metrik,
}
(BASE / "model").mkdir(exist_ok=True)
joblib.dump(model, BASE / "model" / "model_resign.pkl")
(BASE / "model" / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("Tersimpan: model/model_resign.pkl dan model/meta.json")
