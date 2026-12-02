"""
Aplikasi Rekomendasi Pakan Udang Vannamei (Hybrid XGBoost-Fuzzy Logic)
Format day to day: data harian hari ini -> rekomendasi pakan hari berikutnya.
Jalankan dengan:  streamlit run app.py
"""
import io
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import pipeline_pakan as pp

st.set_page_config(page_title="Rekomendasi Pakan Udang Vannamei", page_icon="🦐", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))
BIRU, ORANYE = "#2E75B6", "#C55A11"

@st.cache_resource
def _model():
    return pp.muat_model()

def tampil_gambar(fig, lebar=760):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    st.image(buf.getvalue(), width=lebar)

def _templat_csv():
    return pd.read_csv(os.path.join(BASE, "contoh_data_harian.csv"))

# ------------------------------------------------------------------ panel masukan
# Nilai awal: contoh data Pond 2 pada DOC 90 (hari target DOC 91, rencana panen parsial 17,38%)
AWAL = dict(pond=2, doc=90, mbw=21.645, size=48.05, bio=3333.17, luas=2500.0,
            ph_p=8.0, ph_s=8.4, t_p=28.0, t_s=31.0, panen=True, persen=17.38)

def _set_luas():
    st.session_state["luas"] = pp.LUAS_POND.get(st.session_state["pond"], 2500.0)

with st.sidebar:
    st.header("Panel Masukan")
    mode = st.radio("Mode masukan", ["Input manual", "Unggah berkas"])
    data_masukan, siap = None, False

    if mode == "Input manual":
        pond = st.selectbox("Kolam (Pond)", [2, 4, 7, 8, 9], key="pond", on_change=_set_luas)
        st.subheader("Data pertumbuhan dan kualitas air")
        st.caption("Data hari ini; hasilnya adalah rekomendasi pakan untuk hari berikutnya.")
        doc = st.number_input("DOC (hari ini)", 30, 150, AWAL["doc"], step=1)
        mbw = st.number_input("MBW (g)", 1.0, 40.0, AWAL["mbw"], step=0.1, format="%.3f")
        size = st.number_input("Size (ekor/kg)", 20.0, 1000.0, AWAL["size"], step=0.1)
        bio = st.number_input("Biomassa (kg)", 10.0, 20000.0, AWAL["bio"], step=10.0)
        luas = st.number_input("Luas kolam (m²)", 100.0, 20000.0, AWAL["luas"], step=25.0, key="luas")
        c1, c2 = st.columns(2)
        ph_p = c1.number_input("pH pagi", 5.5, 10.0, AWAL["ph_p"], step=0.1)
        ph_s = c2.number_input("pH siang", 5.5, 10.0, AWAL["ph_s"], step=0.1)
        t_p = c1.number_input("Suhu pagi (°C)", 20.0, 36.0, AWAL["t_p"], step=0.5)
        t_s = c2.number_input("Suhu siang (°C)", 20.0, 36.0, AWAL["t_s"], step=0.5)
        st.subheader("Rencana panen parsial")
        panen = st.checkbox("Hari target direncanakan panen parsial", value=AWAL["panen"])
        persen = st.number_input("Persentase panen (%)", 0.0, 100.0, AWAL["persen"], step=0.5,
                                 disabled=not panen)
        if st.button("Prediksi Pakan", type="primary"):
            data_masukan = pd.DataFrame([{
                "Pond": pond, "DOC": doc, "MBW": mbw, "Size": size, "Biomassa": bio, "Luas": luas,
                "pH_Pagi": ph_p, "pH_Siang": ph_s, "Suhu_Pagi": t_p, "Suhu_Siang": t_s,
                "Persen_Panen_Target": persen if panen else 0.0}])
            siap = True
    else:
        st.caption("Satu baris = data harian satu kolam pada satu hari (hari ini). "
                   "Kolom: " + ", ".join(pp.KOLOM_MASUKAN))
        st.download_button("Unduh templat CSV", _templat_csv().to_csv(index=False).encode("utf-8"),
                           "contoh_data_harian.csv", "text/csv")
        berkas = st.file_uploader("Unggah berkas CSV/Excel", type=["csv", "xlsx"])
        if st.button("Prediksi Pakan", type="primary"):
            if berkas is None:
                st.error("Pilih berkas terlebih dahulu.")
            else:
                try:
                    data_masukan = (pd.read_csv(berkas) if berkas.name.lower().endswith(".csv")
                                    else pd.read_excel(berkas))
                    siap = True
                except Exception as e:
                    st.error(f"Berkas tidak dapat dibaca: {e}")

if siap:
    pesan = pp.validasi(data_masukan)
    if pesan:
        st.session_state.pop("hasil", None)
        st.error("Data tidak valid. Perbaiki masukan berikut:")
        for p in pesan[:15]:
            st.write("• " + p)
    else:
        hasil, detail = pp.rekomendasi(_model(), data_masukan)
        st.session_state["hasil"], st.session_state["detail"] = hasil, detail

# ------------------------------------------------------------------ area utama
st.title("Sistem Rekomendasi Pakan Udang Vannamei (Hybrid XGBoost-Fuzzy)")
st.caption("Prediksi pakan satu hari ke depan (day to day): XGBoost menghasilkan pakan dasar, "
           "lalu logika fuzzy mengoreksinya bila hari target direncanakan panen parsial.")

if "hasil" not in st.session_state:
    st.info("Isi data pada Panel Masukan, lalu tekan **Prediksi Pakan**. "
            "Nilai awal adalah contoh Pond 2 pada DOC 90.")
    st.stop()

hasil, detail = st.session_state["hasil"], st.session_state["detail"]
idx = 0
if len(hasil) > 1:
    label = [f"Pond {r.Pond}: DOC {r.DOC_Masukan} → DOC {r.DOC_Target}" for r in hasil.itertuples()]
    pilih = st.selectbox("Baris untuk indikator dan detail koreksi", label)
    idx = label.index(pilih)
r = hasil.iloc[idx]
POND, DOC_M, DOC_T = int(r.Pond), int(r.DOC_Masukan), int(r.DOC_Target)

m1, m2, m3 = st.columns(3)
m1.metric("Prediksi XGBoost", f"{r.Pred_XGBoost_kg:.2f} kg")
m2.metric("Faktor koreksi fuzzy", f"{r.Faktor_Koreksi:.3f}")
m3.metric("Pakan akhir", f"{r.Pakan_Akhir_kg:.2f} kg", delta=f"{r.Selisih_kg:.2f} kg" if r.Selisih_kg else None,
          delta_color="off")
st.caption(f"Rekomendasi untuk Pond {POND} pada DOC {DOC_T} (berdasarkan data DOC {DOC_M}).")

tab_g, tab_t, tab_f = st.tabs(["Grafik", "Tabel rekomendasi", "Detail koreksi fuzzy"])

with tab_g:
    fig, ax = plt.subplots(figsize=(max(4.5, 0.9 * len(hasil) + 3), 3.6))
    x = np.arange(len(hasil)); w = 0.38
    ax.bar(x - w / 2, hasil.Pred_XGBoost_kg, w, color=BIRU, label="Prediksi XGBoost")
    ax.bar(x + w / 2, hasil.Pakan_Akhir_kg, w, color=ORANYE, label="Setelah koreksi fuzzy")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Pond {a}\nDOC {b}" for a, b in zip(hasil.Pond, hasil.DOC_Target)], fontsize=8)
    ax.set_ylabel("Pakan (kg/hari)"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8)
    ax.set_title("Rekomendasi pakan pada hari target")
    tampil_gambar(fig, lebar=min(900, 360 + 70 * len(hasil)))

with tab_t:
    st.dataframe(hasil)
    st.download_button("Unduh tabel (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       "rekomendasi_pakan.csv", "text/csv")

with tab_f:
    persen = float(r.Persen_Panen_Target)
    if persen <= 0:
        st.info("Hari target tidak direncanakan panen parsial, sehingga tidak ada aturan fuzzy yang aktif "
                "dan faktor koreksi bernilai 1,000. Prediksi XGBoost tidak diubah.")
    else:
        f = pp.hitung_fuzzy(float(r.Pred_XGBoost_kg), persen)
        a, b = st.columns(2)
        a.markdown(f"**Derajat keanggotaan prediksi XGBoost ({r.Pred_XGBoost_kg:.2f} kg)**")
        a.table(pd.DataFrame({"Derajat": f["mu_pred"]}).round(4))
        b.markdown(f"**Derajat keanggotaan persentase panen ({persen:.2f}%)**")
        b.table(pd.DataFrame({"Derajat": f["mu_panen"]}).round(4))
        st.markdown("**Aturan fuzzy (9 aturan if-then)**")
        ar = pd.DataFrame(f["aturan"])
        ar["alpha"] = ar["alpha"].round(4)
        ar["Status"] = np.where(ar["aktif"], "aktif", "tidak aktif")
        st.dataframe(ar.drop(columns="aktif"))
        fig2, ax2 = plt.subplots(figsize=(6, 2.6))
        ax2.fill_between(pp.X_OUT, f["agregat"], color=ORANYE, alpha=.35)
        ax2.plot(pp.X_OUT, f["agregat"], color=ORANYE)
        ax2.axvline(f["faktor"], color="k", ls="--", lw=1)
        ax2.set_xlabel("Faktor koreksi"); ax2.set_ylabel("Derajat")
        ax2.set_title(f"Hasil agregasi dan defuzzifikasi (CoA): faktor = {f['faktor']:.5f}")
        tampil_gambar(fig2, lebar=620)
        st.caption(f"Pakan akhir = {r.Pred_XGBoost_kg:.2f} kg × {f['faktor']:.5f} = {r.Pakan_Akhir_kg:.2f} kg")
