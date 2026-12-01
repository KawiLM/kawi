"""Deteksi bahasa Indonesia yang ringan (tanpa dependensi).

Heuristik berbasis kata fungsi. Cukup untuk menyaring data dan menghitung
KPI "jawaban berbahasa Indonesia". Untuk akurasi lebih tinggi, ganti dengan
model fastText lid.176 di tahap berikutnya.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-zA-Z]+")

ID_WORDS = frozenset(
    """
    yang dan di ke dari ini itu dengan untuk tidak ada akan juga atau pada
    adalah karena bisa saya kamu kami kita mereka dia anda sudah belum harus
    dapat lebih sangat jika kalau agar supaya tetapi tapi namun seperti oleh
    dalam bahwa apa bagaimana mengapa kenapa siapa kapan dimana berapa secara
    sebuah seorang setiap semua banyak beberapa hanya masih sedang telah lagi
    saja pun nya kan ya iya bukan jadi maka serta hal cara
    """.split()
)

EN_WORDS = frozenset(
    """
    the and of to in is that for it with as was on are be this by at from or an
    have not but what which you they we can will would there their has been were
    if do does how why when where who your our about into
    """.split()
)


def indonesian_ratio(text: str) -> float:
    """Proporsi kata fungsi Indonesia di antara semua kata fungsi yang dikenali."""
    words = [w.lower() for w in _WORD.findall(text)]
    id_hits = sum(1 for w in words if w in ID_WORDS)
    en_hits = sum(1 for w in words if w in EN_WORDS)
    total = id_hits + en_hits
    if total == 0:
        return 0.0
    return id_hits / total


def is_indonesian(text: str, threshold: float = 0.6, min_hits: int = 2) -> bool:
    words = [w.lower() for w in _WORD.findall(text)]
    id_hits = sum(1 for w in words if w in ID_WORDS)
    if id_hits < min_hits and len(words) >= 8:
        return False
    if len(words) < 8:
        # teks sangat pendek: cukup satu kata fungsi Indonesia, tanpa dominasi Inggris
        return id_hits >= 1 and indonesian_ratio(text) >= threshold
    return indonesian_ratio(text) >= threshold
