"""Streamlit dashboard: streamlit run dashboard/app.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from verity.corpus import load_corpus  # noqa: E402
from verity.evaluate import load_eval, run_evaluation  # noqa: E402
from verity.gateway import VerityGateway  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


@st.cache_resource
def gateway() -> VerityGateway:
    return VerityGateway(load_corpus(DATA / "sample_corpus.json"))


st.set_page_config(page_title="Verity", page_icon="🛡️")
st.title("🛡️ Verity — RAG reliability gateway")
query = st.text_input("Question", "What does expected calibration error measure?")
if st.button("Ask") and query:
    result = gateway().ask(query)
    st.metric("Decision", result.decision.value.upper(), f"{result.confidence:.0%} confident")
    st.progress(result.confidence)
    if result.answer:
        st.success(result.answer)
    else:
        st.warning(f"Abstained: {result.abstain_reason.value if result.abstain_reason else ''}")
    for citation in result.citations:
        st.markdown(f"**[{citation['chunk_id']}] {citation['title']}** — {citation['text']}")

if st.button("Run evaluation suite"):
    report = run_evaluation(gateway(), load_eval(DATA / "eval_queries.json"))
    st.json(report.to_dict())
