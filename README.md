# Prediksi Karyawan Resign

Aplikasi web untuk memprediksi risiko karyawan resign (*employee attrition*) memakai model machine learning
yang dilatih di Google Colab. Proyek Tugas Besar Machine Learning, mengikuti framework **CRISP-DM**.

- **Model:** Logistic Regression (hasil tuning), disimpan sebagai `model/model_resign.pkl`
- **Backend:** FastAPI (Python) memuat model dan menyediakan endpoint prediksi
- **Antarmuka:** VueJS 3 (satu halaman, sudah termasuk di dalam proyek, tanpa proses build)
- **Dataset:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (Kaggle, data fiktif)

## Hasil model (data uji, 294 karyawan)

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0,759 | 0,360 | 0,660 | 0,466 | 0,801 |

Model berstatus *goodfit* (selisih ROC-AUC latih dan uji 0,064). Precision rendah berarti ada cukup banyak
alarm palsu; ini pertukaran yang disengaja demi recall yang lebih tinggi.

## Struktur proyek

```
prediksi-karyawan-resign/
├── app/
│   ├── main.py              # API FastAPI
│   └── static/
│       ├── index.html       # antarmuka VueJS
│       └── vendor/          # Vue 3.5.13 (disertakan, jalan tanpa internet)
├── model/
│   ├── model_resign.pkl     # model dari Google Colab
│   └── meta.json            # nilai default, opsi dropdown, metrik
├── train_model.py           # melatih ulang model (opsional)
├── requirements.txt
└── README.md
```

## Cara menjalankan

Butuh Python 3.10 atau lebih baru.

```bash
# 1. (disarankan) buat virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

# 2. pasang dependensi
pip install -r requirements.txt

# 3. jalankan server
uvicorn app.main:app --reload
```

Buka **http://127.0.0.1:8000** di browser. Dokumentasi API otomatis ada di **http://127.0.0.1:8000/docs**.

## Memakai model dari Google Colab sendiri

1. Di Colab, unduh file model: `from google.colab import files; files.download("model_resign.pkl")`
2. Letakkan di folder `model/` (timpa file yang ada).
3. Pastikan versi scikit-learn di komputer sama dengan di Colab (proyek ini dipasang dengan versi 1.6.1). Cek di Colab dengan
   `import sklearn; print(sklearn.__version__)`, lalu pasang di komputer dengan
   `pip install scikit-learn==<versi tersebut>`.

Kalau model dari Colab gagal dimuat karena beda versi, buat ulang model yang cocok dengan komputermu:
unduh dataset dari Kaggle, simpan sebagai `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`, lalu jalankan
`python train_model.py`. Pipeline dan parameternya sama dengan notebook Part 2.

## Endpoint API

| Method | Path | Fungsi |
|---|---|---|
| GET | `/api/health` | Cek server hidup |
| GET | `/api/meta` | Opsi form, batas angka, nilai default, metrik model |
| POST | `/api/predict` | Prediksi risiko resign dari data karyawan |

Contoh permintaan:

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 24, "MonthlyIncome": 2200, "OverTime": "Yes", "JobSatisfaction": 1}'
```

Kolom yang tidak dikirim diisi nilai median (angka) atau modus (kategori) dari data latih.

## Catatan penting

- Skor yang tampil adalah **skor risiko relatif**, bukan peluang sebenarnya, karena model dilatih dengan
  `class_weight="balanced"` (hanya sekitar 16% karyawan di data yang resign).
- Aplikasi ini **alat bantu diskusi HR**, bukan dasar memecat atau menolak karyawan.
- Penjelasan faktor tidak menampilkan atribut sensitif (usia, status pernikahan, jenis kelamin).
- Dataset bersifat fiktif, sehingga hasil tidak mewakili perusahaan sungguhan.
