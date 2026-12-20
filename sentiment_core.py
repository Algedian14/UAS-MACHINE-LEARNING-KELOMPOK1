"""Fungsi bersama untuk notebook dan aplikasi (pembersihan teks, aspek keluhan, penjelasan prediksi)."""
import re
import numpy as np

LABELS = ["negatif", "netral", "positif"]

# Kontribusi desain: kamus aspek keluhan layanan publik digital (disusun tim, perlu divalidasi dari data).
ASPECTS = {
    "Login/OTP/Akun": ["login", "masuk", "otp", "verifikasi", "daftar", "akun", "password", "sandi", "kode"],
    "Performa/Error": ["lambat", "lemot", "error", "eror", "bug", "crash", "force close", "loading", "hang", "gagal", "keluar sendiri"],
    "Data/Layanan": ["data", "nik", "kartu", "bpjs", "faskes", "saldo", "klaim", "iuran", "tiket", "jadwal"],
    "Pembayaran/Transaksi": ["bayar", "pembayaran", "transaksi", "refund", "saldo", "qris", "topup"],
    "Tampilan/Update": ["update", "pembaruan", "tampilan", "fitur", "versi", "menu", "ribet", "susah"],
    "Pelayanan/CS": ["admin", "cs", "layanan", "petugas", "respon", "pengaduan", "bantuan", "hubungi"],
}

_URL = re.compile(r"https?://\S+|www\.\S+")
_NONALNUM = re.compile(r"[^a-z0-9\s]")
_REPEAT = re.compile(r"(.)\1{2,}")
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Huruf kecil, hapus URL/simbol, rapikan huruf berulang ('bagusss' -> 'baguss'), rapikan spasi."""
    t = str(text).lower()
    t = _URL.sub(" ", t)
    t = _NONALNUM.sub(" ", t)
    t = _REPEAT.sub(r"\1\1", t)
    return _SPACE.sub(" ", t).strip()


def tag_aspects(text: str):
    """Kembalikan daftar aspek keluhan yang terdeteksi di teks (berbasis kata kunci)."""
    t = " " + clean_text(text) + " "
    found = []
    for aspect, kws in ASPECTS.items():
        if any(f" {k} " in t for k in kws):
            found.append(aspect)
    return found


def explain_prediction(pipe, text: str, top_k: int = 5):
    """Prediksi + kata yang paling mendorong keputusan model (khusus pipeline TF-IDF + model linear).

    Mengembalikan (label, probabilitas per kelas, [(kata, kontribusi), ...]).
    """
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([text])
    classes = list(clf.classes_)
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(x)[0]
    else:  # LinearSVC: ubah skor ke pseudo-probabilitas dengan softmax
        s = clf.decision_function(x)[0]
        e = np.exp(s - s.max())
        proba = e / e.sum()
    pred_idx = int(np.argmax(proba))
    coef = clf.coef_[pred_idx]
    names = vec.get_feature_names_out()
    row = x.tocoo()
    contrib = sorted(((names[j], float(v * coef[j])) for j, v in zip(row.col, row.data)),
                     key=lambda p: p[1], reverse=True)
    top = [c for c in contrib if c[1] > 0][:top_k]
    return classes[pred_idx], dict(zip(classes, map(float, proba))), top
