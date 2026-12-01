import pytest

from lauca.feedback import FeedbackStore, export_dpo, export_sft

Q = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Apa itu hujan?"}]


def test_store_and_export(tmp_path):
    st = FeedbackStore(tmp_path / "f.sqlite")
    good = st.log_turn("lauca", Q, "Hujan adalah air yang jatuh dari awan ke permukaan bumi.", consent=True)
    bad = st.log_turn("lauca", Q, "Rain is water.", consent=True)
    private = st.log_turn("lauca", Q, "Hujan adalah air yang jatuh dari langit ke bumi kita.", consent=False)
    st.add_feedback(good, 1)
    st.add_feedback(bad, -1, "Hujan adalah titik air yang jatuh dari awan karena kondensasi uap air.")
    st.add_feedback(private, 1)
    with pytest.raises(KeyError):
        st.add_feedback("tidak-ada", 1)
    with pytest.raises(ValueError):
        st.add_feedback(good, 5)

    rows = st.rows()
    assert {r["id"] for r in rows} == {good, bad}  # tanpa consent tidak diekspor
    sft = export_sft(rows)
    assert len(sft) == 2 and sft[0]["messages"][-1]["role"] == "assistant"
    dpo = export_dpo(rows)
    assert len(dpo) == 1 and dpo[0]["rejected"] == "Rain is water."
