from lauca.tokenizer import ASSISTANT, BOS, END, EOS, SPECIAL_TOKENS, LaucaTokenizer


def test_special_ids_and_roundtrip(tokenizer_dir):
    tok = LaucaTokenizer(tokenizer_dir)
    for i, s in enumerate(SPECIAL_TOKENS):
        assert tok.tok.token_to_id(s) == i
    text = "Saya membaca buku sejarah, 123 kali! Émoji? ok"
    assert tok.decode(tok.encode(text)) == text
    doc = tok.encode_document("Kami menanam padi.")
    assert doc[0] == BOS and doc[-1] == EOS


def test_chat_labels_only_assistant(tokenizer_dir):
    tok = LaucaTokenizer(tokenizer_dir)
    msgs = [{"role": "system", "content": "Kamu Lauca."},
            {"role": "user", "content": "Apa itu padi?"},
            {"role": "assistant", "content": "Padi adalah tanaman."}]
    ids, labels = tok.encode_chat(msgs)
    assert len(ids) == len(labels) and ids[0] == BOS
    learned = [t for t in labels if t != -100]
    assert tok.decode(learned) == "Padi adalah tanaman."
    assert learned[-1] == END
    gen_ids, _ = tok.encode_chat(msgs[:2], add_generation_prompt=True)
    assert ASSISTANT in gen_ids
