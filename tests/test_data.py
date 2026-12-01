from lauca.data import clean_records, dedup_records, find_contamination, is_indonesian, to_messages
from lauca.data.clean import scrub_pii


def test_is_indonesian():
    assert is_indonesian("Saya sedang belajar membuat model bahasa yang bisa jalan di laptop.")
    assert not is_indonesian("This is an English sentence that should not pass the filter at all.")


def test_to_messages_alpaca_and_prompt():
    m = to_messages({"instruction": "Ringkas", "input": "teks", "output": "hasil"})
    assert [x["role"] for x in m] == ["user", "assistant"]
    assert m[0]["content"] == "Ringkas\n\nteks"
    m = to_messages({"prompt": "a", "response": "b"}, system="sys")
    assert m[0] == {"role": "system", "content": "sys"}


def test_clean_records_filters_and_stats():
    recs = [
        {"prompt": "Apa itu air?", "response": "Air adalah zat cair yang ada di sekitar kita dan sangat penting."},
        {"prompt": "What?", "response": "This answer is written in English and is not what we want here."},
        {"prompt": "x"},
        {"messages": [{"role": "assistant", "content": "salah urutan"}]},
    ]
    stats = {}
    out = list(clean_records(recs, stats=stats, require_indonesian=True))
    assert len(out) == 1
    assert stats["bukan_indonesia"] == 1 and stats["skema_rusak"] == 1 and stats["urutan_role"] == 1


def test_scrub_pii():
    s = scrub_pii("hubungi 081234567890 atau a.b@contoh.id, NIK 3171234567890123")
    assert "[TELEPON]" in s and "[EMAIL]" in s and "[NIK]" in s


def _r(p):
    return {"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": "ok"}]}


def test_dedup_exact_and_near():
    rows = [_r("Jelaskan cara kerja mesin uap secara singkat dan jelas"),
            _r("jelaskan  cara kerja mesin uap secara singkat dan jelas"),
            _r("Jelaskan cara kerja mesin uap secara singkat dan jelas ya"),
            _r("Apa ibu kota Jawa Barat?")]
    assert len(dedup_records(rows)) == 2


def test_contamination():
    golden = [{"id": "g1", "prompt": "Kenapa langit berwarna biru pada siang hari?"}]
    train = [_r("Kenapa langit berwarna biru pada siang hari?"), _r("Resep nasi goreng")]
    hits = find_contamination(train, golden)
    assert [(i, g) for i, g, _ in hits] == [(0, "g1")]
