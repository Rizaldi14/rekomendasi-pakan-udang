"""
Modul pra-pemrosesan, model XGBoost, dan sistem fuzzy (Mamdani).
Isinya sama dengan bagian 3.3, 4.1, dan 4.2 pada notebook Google Colab,
sehingga hasil di aplikasi identik dengan hasil di Colab.

Format day to day: data harian hari ke-d dipakai untuk memprediksi pakan
hari ke-(d+1). Tidak ada fitur lag dan tidak ada horizon t+2 dan seterusnya.
"""
import os
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

FITUR = ["DOC", "MBW", "Size", "Biomassa", "Luas",
         "pH_Pagi", "pH_Siang", "Suhu_Pagi", "Suhu_Siang"]
KOLOM_MASUKAN = ["Pond"] + FITUR + ["Persen_Panen_Target"]
LUAS_POND = {2: 2500.0, 4: 2500.0, 7: 2500.0, 8: 2500.0, 9: 1225.0}

# Rentang yang dianggap wajar (berdasarkan data lima kolam sampel)
BATAS = {
    "DOC": (30, 150), "MBW": (1, 40), "Size": (20, 1000), "Biomassa": (10, 20000),
    "Luas": (100, 20000), "pH_Pagi": (5.5, 10), "pH_Siang": (5.5, 10),
    "Suhu_Pagi": (20, 36), "Suhu_Siang": (20, 36), "Persen_Panen_Target": (0, 100),
}

# ------------------------------------------------------------------ model
def muat_model(folder=None):
    folder = folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_xgb")
    model = XGBRegressor()
    model.load_model(os.path.join(folder, "model_pakan.json"))
    return model

# ------------------------------------------------------- validasi & fitur
def validasi(df):
    """Mengembalikan daftar pesan kesalahan (kosong bila data valid)."""
    pesan = []
    hilang = [k for k in KOLOM_MASUKAN if k not in df.columns]
    if hilang:
        return ["Kolom tidak ditemukan: " + ", ".join(hilang)]
    if df.empty:
        return ["Data kosong."]
    for i, baris in df.reset_index(drop=True).iterrows():
        for k in KOLOM_MASUKAN:
            v = baris[k]
            if pd.isna(v):
                pesan.append(f"Baris {i + 1}: kolom {k} kosong.")
                continue
            if k in BATAS:
                lo, hi = BATAS[k]
                if not (lo <= float(v) <= hi):
                    pesan.append(f"Baris {i + 1}: {k} = {v} di luar rentang {lo} sampai {hi}.")
    return pesan

def buat_fitur(df):
    """Membentuk fitur model. Kepadatan tebar (Biomassa / Luas) dihitung untuk
    keperluan tampilan saja; model memakai sembilan fitur pada FITUR."""
    d = df.copy()
    d["Kepadatan_Tebar"] = d["Biomassa"].astype(float) / d["Luas"].astype(float)
    return d[FITUR].astype(float), d

def prediksi_xgb(model, df):
    X, _ = buat_fitur(df)
    return model.predict(X)

# ------------------------------------------------------------------ fuzzy
def trapmf(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    naik = (x - a) / (b - a) if b > a else (x >= a).astype(float)
    turun = (d - x) / (d - c) if d > c else (x <= d).astype(float)
    return np.clip(np.minimum(naik, turun), 0, 1)

def trimf(x, a, b, c):
    return trapmf(x, a, b, b, c)

MF_PANEN = {"KECIL": lambda x: trimf(x, 0, 10, 20),
            "SEDANG": lambda x: trimf(x, 15, 30, 45),
            "BESAR": lambda x: trapmf(x, 40, 60, 100, 100)}
MF_PRED = {"RENDAH": lambda x: trimf(x, 0, 55, 75),
           "NORMAL": lambda x: trimf(x, 65, 90, 115),
           "TINGGI": lambda x: trapmf(x, 105, 125, 200, 200)}
X_OUT = np.arange(0.40, 1.0 + 1e-9, 0.001)
MF_OUT = {"PK": trimf(X_OUT, 0.80, 0.90, 1.00),
          "PM": trimf(X_OUT, 0.60, 0.725, 0.85),
          "PB": trapmf(X_OUT, 0.40, 0.45, 0.60, 0.65)}
NAMA_OUT = {"PK": "Penurunan Kecil", "PM": "Penurunan Sedang", "PB": "Penurunan Besar"}
ATURAN = [("RENDAH", "KECIL", "PK"), ("RENDAH", "SEDANG", "PM"), ("RENDAH", "BESAR", "PB"),
          ("NORMAL", "KECIL", "PK"), ("NORMAL", "SEDANG", "PM"), ("NORMAL", "BESAR", "PB"),
          ("TINGGI", "KECIL", "PM"), ("TINGGI", "SEDANG", "PB"), ("TINGGI", "BESAR", "PB")]

def hitung_fuzzy(prediksi_kg, persen_panen):
    """Inferensi Mamdani. Mengembalikan faktor koreksi beserta rincian
    (derajat keanggotaan, aturan aktif, dan kurva agregat) agar dapat ditelusuri."""
    x_pred = float(np.clip(prediksi_kg, 0, 200))
    x_panen = float(np.clip(persen_panen, 0, 100))
    mu_pred = {k: float(f(x_pred)) for k, f in MF_PRED.items()}
    mu_panen = {k: float(f(x_panen)) for k, f in MF_PANEN.items()}
    agregat = np.zeros_like(X_OUT)
    aturan = []
    for no, (p, n, out) in enumerate(ATURAN, 1):
        alpha = min(mu_pred[p], mu_panen[n])                       # AND = MIN
        aturan.append({"Aturan": f"R{no}", "Jika prediksi": p, "dan panen": n,
                       "Maka": NAMA_OUT[out], "alpha": alpha, "aktif": alpha > 0})
        agregat = np.maximum(agregat, np.minimum(alpha, MF_OUT[out]))  # agregasi = MAX
    if agregat.sum() == 0:
        faktor = 1.0
    else:
        faktor = float((X_OUT * agregat).sum() / agregat.sum())    # Centroid of Area
    return {"faktor": faktor, "mu_pred": mu_pred, "mu_panen": mu_panen,
            "aturan": aturan, "agregat": agregat}

def faktor_koreksi(prediksi_kg, persen_panen):
    """Faktor koreksi; bernilai 1 bila hari target tidak direncanakan panen parsial."""
    if persen_panen is None or persen_panen <= 0:
        return 1.0
    return hitung_fuzzy(prediksi_kg, persen_panen)["faktor"]

# ------------------------------------------------------------ rekomendasi
def rekomendasi(model, df):
    """Satu baris masukan (data hari ke-d) menghasilkan satu rekomendasi pakan hari ke-(d+1)."""
    d = df.reset_index(drop=True).copy()
    d["Pred_XGBoost"] = prediksi_xgb(model, d)
    d["Faktor_Koreksi"] = [faktor_koreksi(p, s) for p, s in zip(d.Pred_XGBoost, d.Persen_Panen_Target)]
    d["Pakan_Akhir"] = d.Pred_XGBoost * d.Faktor_Koreksi
    hasil = pd.DataFrame({
        "Pond": d["Pond"].astype(int),
        "DOC_Masukan": d["DOC"].astype(int),
        "DOC_Target": d["DOC"].astype(int) + 1,
        "Persen_Panen_Target": d["Persen_Panen_Target"].astype(float),
        "Pred_XGBoost_kg": d["Pred_XGBoost"].round(2),
        "Faktor_Koreksi": d["Faktor_Koreksi"].round(5),
        "Pakan_Akhir_kg": d["Pakan_Akhir"].round(2),
    })
    hasil["Selisih_kg"] = (hasil["Pakan_Akhir_kg"] - hasil["Pred_XGBoost_kg"]).round(2) + 0.0
    return hasil, d
