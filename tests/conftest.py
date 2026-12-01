import random

import pytest

_SUBJ = ["Saya", "Kami", "Mereka", "Petani itu", "Guru kami", "Anak-anak", "Pemerintah daerah", "Warga desa"]
_VERB = ["membaca", "menulis", "membangun", "menanam", "mempelajari", "membersihkan", "menjual", "membeli"]
_OBJ = ["buku sejarah", "rumah baru", "padi di sawah", "bahasa Indonesia", "jalan desa", "sayuran segar",
        "kode program", "peta wilayah"]
_TAIL = ["dengan sangat teliti", "pada pagi hari", "karena itu penting", "untuk masa depan", "di kota ini",
         "yang ada di sekitar", "bersama keluarga", "setiap minggu"]


def make_corpus(n_docs: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    docs = []
    for _ in range(n_docs):
        sents = [f"{rng.choice(_SUBJ)} {rng.choice(_VERB)} {rng.choice(_OBJ)} {rng.choice(_TAIL)}."
                 for _ in range(rng.randint(8, 14))]
        docs.append(" ".join(sents))
    return docs


@pytest.fixture(scope="session")
def corpus():
    return make_corpus(300)


@pytest.fixture(scope="session")
def tokenizer_dir(tmp_path_factory, corpus):
    from lauca.tokenizer import train_tokenizer

    out = tmp_path_factory.mktemp("tok")
    train_tokenizer(corpus, vocab_size=400, out_dir=out)
    return out


@pytest.fixture(scope="session")
def shard_dir(tmp_path_factory, corpus, tokenizer_dir):
    from lauca.data.shards import build_shards
    from lauca.tokenizer import LaucaTokenizer

    out = tmp_path_factory.mktemp("shards")
    build_shards(corpus, LaucaTokenizer(tokenizer_dir), out, val_every=10, min_chars=50, dedup=False)
    return out
