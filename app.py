"""Prototipe Streamlit: analisis sentimen + penjelasan + peta aspek keluhan layanan publik.
Jalankan: streamlit run app.py
"""
from collections import Counter
from pathlib import Path
import joblib, pandas as pd, streamlit as st
from sentiment_core import clean_text, tag_aspects, explain_prediction

st.set_page_config(page_title="Analisis Ulasan Layanan Publik", page_icon="📋", layout="wide")
MODEL_PATH = Path(__file__).parent / "models" / "model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

bundle = load_model()
st.title("📋 Analisis Ulasan Layanan Publik Digital")
st.caption("Prototipe project akhir Machine Learning, Informatika UNIB. Hasil bersifat alat bantu, bukan keputusan akhir.")
if bundle is None:
    st.error("Model belum ada. Jalankan notebook `notebooks/01_eksperimen_sentimen.ipynb` sampai sel terakhir untuk membuat `models/model.joblib`.")
    st.stop()
pipe = bundle["pipeline"]
with st.sidebar:
    st.subheader("Tentang model")
    st.write(f"**Model:** {bundle['model']}")
    st.write(f"**Data latih:** {bundle['sumber_data']}")
    m = bundle.get("metrics", {})
    st.write(f"Akurasi uji: {m.get('accuracy', float('nan')):.3f}  \nMacro-F1 uji: {m.get('macro_F1', float('nan')):.3f}")
    st.info("Aspek keluhan dideteksi dengan kamus kata kunci, sehingga bisa meleset. Selalu cek ulasan aslinya.")

COLORS = {"negatif": "🔴", "netral": "🟡", "positif": "🟢"}
tab1, tab2 = st.tabs(["Satu ulasan", "Banyak ulasan (CSV)"])

with tab1:
    text = st.text_area("Tempel ulasan pengguna", height=120, placeholder="Contoh: Aplikasi sering error dan OTP tidak masuk...")
    if st.button("Analisis", type="primary") and text.strip():
        label, proba, top = explain_prediction(pipe, clean_text(text))
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Sentimen", f"{COLORS.get(label, '')} {label}")
            st.bar_chart(pd.Series(proba, name="probabilitas"))
        with c2:
            st.markdown("**Kata yang paling mendorong prediksi ini:**")
            st.write(", ".join(f"`{w}`" for w, _ in top) or "_tidak ada kata dominan_")
            asp = tag_aspects(text)
            st.markdown("**Aspek keluhan terdeteksi:**")
            st.write(", ".join(asp) if asp else "_tidak terdeteksi_")
        if max(proba.values()) < 0.6:
            st.warning("Keyakinan model rendah (<60%). Sebaiknya diperiksa manual.")

with tab2:
    up = st.file_uploader("Unggah CSV ulasan", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        col = st.selectbox("Kolom teks ulasan", df.columns)
        if st.button("Analisis semua ulasan"):
            df = df.dropna(subset=[col]).copy()
            df["sentimen"] = pipe.predict(df[col].astype(str).map(clean_text))
            df["aspek"] = df[col].astype(str).map(lambda t: ", ".join(tag_aspects(t)))
            a, b = st.columns(2)
            with a:
                st.subheader("Sebaran sentimen")
                st.bar_chart(df["sentimen"].value_counts())
            with b:
                st.subheader("Prioritas keluhan (aspek pada ulasan negatif)")
                cnt = Counter(x for s in df.loc[df.sentimen == "negatif", "aspek"] for x in s.split(", ") if x)
                if cnt: st.bar_chart(pd.Series(cnt).sort_values(ascending=False))
                else: st.write("Tidak ada aspek keluhan terdeteksi.")
            st.subheader("Contoh ulasan negatif per aspek")
            for asp_name, n in Counter(cnt).most_common(3):
                with st.expander(f"{asp_name} ({n} ulasan)"):
                    ex = df[(df.sentimen == "negatif") & df.aspek.str.contains(asp_name, regex=False)][col].head(5)
                    for e in ex: st.write("• " + str(e)[:300])
            st.download_button("Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"), "hasil_analisis.csv", "text/csv")
