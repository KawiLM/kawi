import torch
import torch.nn.functional as F

from lauca.data.shards import iter_clean_docs
from lauca.data.sources import PARTS, TECH_SITES, Source, _record, keep
from lauca.eval.mc import evaluate_mc, load_mc, make_scorer
from lauca.model import Lauca, LaucaConfig
from lauca.tokenizer import BOS, LaucaTokenizer


def test_stackexchange_site_filter():
    src = PARTS["tech-p00"].sources[0]
    assert "serverfault.com" in TECH_SITES and "stackoverflow.com" not in TECH_SITES
    row = {"text": "How to restart nginx?\n    sudo systemctl restart nginx", "metadata": {"site": "serverfault.com"}}
    assert keep(row, src) and _record(row)["text"].startswith("How")
    assert not keep({**row, "metadata": {"site": "cooking.stackexchange.com"}}, src)
    assert not keep({**row, "metadata": {"site": "unix.meta.stackexchange.com"}}, src)
    scored = Source("x", [], min_score=3)
    assert keep({"int_score": 4}, scored) and not keep({"int_score": 2}, scored)
    assert PARTS["tech-p01"].sources[0].sites == frozenset(["stackoverflow.com"])


def test_mixed_kind_keeps_code_and_scrubs_pii():
    doc = "Kirim log ke admin@contoh.co.id lalu jalankan:\n\n    for i in range(3):\n        print(i)\n" * 5
    out = list(iter_clean_docs([doc], min_chars=20, kind="mixed"))
    assert out and "[EMAIL]" in out[0]["text"] and "        print(i)" in out[0]["text"]


def test_mc_scorer_matches_manual_logprob(tokenizer_dir):
    tok = LaucaTokenizer(tokenizer_dir)
    torch.manual_seed(0)
    model = Lauca(LaucaConfig(vocab_size=tok.vocab_size, dim=32, n_layers=1, n_heads=2, n_kv_heads=1,
                              ffn_dim=64, max_seq_len=64)).eval()
    score = make_scorer(model, tok)
    ctx, cont = "Question: apa itu TCP?\nAnswer:", " protokol"
    got = score(ctx, [cont])[0]
    ids = [BOS, *tok.encode(ctx), *tok.encode(cont)]
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids[:-1]]), torch.tensor([ids[1:]]))
    lp = F.log_softmax(logits[0], -1)
    n = len(tok.encode(cont))
    want = sum(float(lp[i, ids[i + 1]]) for i in range(len(ids) - 1 - n, len(ids) - 1))
    assert abs(got - want) < 1e-4


def test_evaluate_mc_with_oracle():
    items = load_mc("data/eval/smoke_mc.jsonl")
    assert len(items) == 3 and items[0]["subject"] == "smoke"

    def oracle(ctx, conts):
        it = next(i for i in items if i["question"] in ctx)
        return [0.0 if j == it["answer"] else -5.0 for j in range(len(conts))]

    res = evaluate_mc(items, oracle)
    assert res["acc"] == 1.0 and res["acc_norm"] == 1.0 and res["by_subject"]["smoke"]["n"] == 3
