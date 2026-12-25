"""Online version of the demo: verdicts already computed by the final system, without the model.

Free hosting has too little memory for the language model, so this page shows its saved answers on
the test claims. The full demo, which checks any claim, is app.py. Run: streamlit run online/app.py
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.display import show  # noqa: E402

NAMES = {"SUPPORTED": "true", "REFUTED": "false"}


@st.cache_data
def load() -> dict:
    """Saved passages and verdicts."""
    with gzip.open(Path(__file__).with_name("verdicts.json.gz"), "rt") as f:
        return json.load(f)


def main() -> None:
    """Page layout."""
    st.set_page_config(page_title="Financial claim verification", page_icon="🔎")
    st.title("Financial claim verification")
    data = load()
    verdicts, passages = data["verdicts"], data["passages"]
    st.write("Checks a numerical claim against company annual reports, and shows the evidence.")
    st.info(f"This online version shows the saved answers of the model on the {len(verdicts):,} claims of the test set, about "
            "companies it never saw in training. The full version, which checks any claim, runs locally (see the README).")
    with st.sidebar:
        st.header("Choose a claim")
        company = st.selectbox("Company", ["All", *sorted({v["claim"].split("'s ")[0].removeprefix("In ") for v in verdicts})])
        answer = st.selectbox("Answer of the system", ["All", "Supported", "Refuted", "Unsure"])
        mistakes = st.checkbox("Only its mistakes")
        st.metric("Accuracy on the test set", "85.0%", help="When the system always answers, without 'Unsure'")
    kept = [v for v in verdicts if (company == "All" or v["claim"].startswith(f"In {company}'s "))
            and (answer == "All" or v["label"] == answer.upper())
            and (not mistakes or v["label"] not in ("UNSURE", v["truth"]))]
    if not kept:
        st.warning("No claim matches these filters.")
        return
    index = st.selectbox(f"Claim ({len(kept):,} available)", range(len(kept)), format_func=lambda i: kept[i]["claim"])
    verdict = kept[index]
    show(SimpleNamespace(**{**verdict, "passages": [{"id": i, **passages[i]} for i in verdict["passages"]],
                            "retrieval_ms": 0, "verification_ms": 0}))
    st.caption(f"In the dataset, this claim is {NAMES[verdict['truth']]}.")


if __name__ == "__main__":
    main()
