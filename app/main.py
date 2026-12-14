"""
API prediksi karyawan resign (FastAPI).

Menjalankan model_resign.pkl (hasil Google Colab) dan menyajikan antarmuka web (VueJS).
Jalankan dari folder utama proyek:  uvicorn app.main:app --reload
"""
import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

BASE = Path(__file__).resolve().parent.parent
STATIC = BASE / "app" / "static"

# ---- Muat model dan metadata sekali saat server menyala ----
model = joblib.load(BASE / "model" / "model_resign.pkl")
meta = json.loads((BASE / "model" / "meta.json").read_text(encoding="utf-8"))
COLUMNS, DEFAULTS = meta["columns"], meta["defaults"]
CATS, RANGES = meta["categories"], meta["ranges"]

# Batas tingkat risiko. 0,50 adalah ambang keputusan model (>= 0,50 diprediksi resign).
BATAS_SEDANG, BATAS_TINGGI = 0.35, 0.50

# Faktor penjelas hanya ditampilkan untuk kolom yang bisa diisi di form dan tidak sensitif.
# Usia, status pernikahan, dan jenis kelamin tetap dipakai model, tetapi tidak disorot sebagai "penyebab".
FAKTOR_BOLEH = {
    "MonthlyIncome", "DistanceFromHome", "TotalWorkingYears", "YearsAtCompany",
    "YearsSinceLastPromotion", "StockOptionLevel", "JobSatisfaction",
    "EnvironmentSatisfaction", "WorkLifeBalance", "OverTime", "BusinessTravel",
    "JobRole", "Department",
}

app = FastAPI(title="Prediksi Karyawan Resign", version="1.0.0")


class Karyawan(BaseModel):
    """Input dari form. Semua opsional; kolom yang kosong diisi nilai tipikal (median/modus)."""
    model_config = ConfigDict(extra="forbid")

    Age: Optional[int] = None
    MonthlyIncome: Optional[int] = None
    DistanceFromHome: Optional[int] = None
    TotalWorkingYears: Optional[int] = None
    YearsAtCompany: Optional[int] = None
    YearsSinceLastPromotion: Optional[int] = None
    StockOptionLevel: Optional[int] = None
    JobSatisfaction: Optional[int] = None
    EnvironmentSatisfaction: Optional[int] = None
    WorkLifeBalance: Optional[int] = None
    OverTime: Optional[str] = None
    BusinessTravel: Optional[str] = None
    MaritalStatus: Optional[str] = None
    JobRole: Optional[str] = None
    Department: Optional[str] = None


def buat_baris(data: dict) -> pd.DataFrame:
    """Gabungkan input dengan nilai default lalu validasi."""
    baris = dict(DEFAULTS)
    for kolom, nilai in data.items():
        if nilai is None:
            continue
        if kolom in CATS and nilai not in CATS[kolom]:
            raise HTTPException(422, f"Nilai '{nilai}' tidak valid untuk {kolom}. Pilihan: {CATS[kolom]}")
        if kolom in RANGES:
            lo, hi = RANGES[kolom]
            if not lo <= nilai <= hi:
                raise HTTPException(422, f"{kolom} harus di antara {lo} dan {hi}.")
        baris[kolom] = nilai
    return pd.DataFrame([baris], columns=COLUMNS)


def hitung_faktor(df: pd.DataFrame):
    """Faktor yang menaikkan/menurunkan skor (khusus model linear). Dibanding karyawan rata-rata."""
    try:
        prep, clf = model.named_steps["prep"], model.named_steps["clf"]
        if not hasattr(clf, "coef_"):
            return [], []
        x = prep.transform(df)
        x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
        kontribusi = x[0] * clf.coef_[0]
        nama = prep.get_feature_names_out()
    except Exception:
        return [], []

    hasil = []
    for n, k in zip(nama, kontribusi):
        if abs(k) < 1e-9:
            continue
        tipe, _, sisa = n.partition("__")
        if tipe == "num":
            kolom, nilai = sisa, df[sisa].iloc[0]
            nilai = nilai.item() if hasattr(nilai, "item") else nilai
        else:
            kolom = next((c for c in CATS if sisa.startswith(c + "_")), sisa)
            nilai = sisa[len(kolom) + 1:]
        if kolom in FAKTOR_BOLEH:
            hasil.append({"fitur": kolom, "nilai": str(nilai), "kontribusi": round(float(k), 3)})
    naik = sorted([h for h in hasil if h["kontribusi"] > 0], key=lambda h: -h["kontribusi"])[:3]
    turun = sorted([h for h in hasil if h["kontribusi"] < 0], key=lambda h: h["kontribusi"])[:3]
    return naik, turun


@app.get("/api/health")
def health():
    return {"status": "ok", "model": meta["model"]}


@app.get("/api/meta")
def get_meta():
    """Opsi dropdown, batas angka, nilai default, dan metrik model untuk antarmuka."""
    return {k: meta[k] for k in ("model", "defaults", "categories", "ranges", "metrics")}


@app.post("/api/predict")
def predict(data: Karyawan):
    df = buat_baris(data.model_dump())
    skor = float(model.predict_proba(df)[0, 1])
    if skor >= BATAS_TINGGI:
        tingkat = "Tinggi"
    elif skor >= BATAS_SEDANG:
        tingkat = "Sedang"
    else:
        tingkat = "Rendah"
    naik, turun = hitung_faktor(df)
    return {
        "skor": round(skor, 4),
        "persen": round(skor * 100, 1),
        "prediksi": "Resign" if skor >= BATAS_TINGGI else "Bertahan",
        "tingkat_risiko": tingkat,
        "faktor_naik": naik,
        "faktor_turun": turun,
    }


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def beranda():
    return FileResponse(STATIC / "index.html")
