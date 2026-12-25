"""Online version of the demo: the saved answers of the final system.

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
FIRST = "In Aon's 2011 annual report, the percent of the increase in the operating income from 2010 to 2011 was 10.1%."

from src.display import setup, show, show_claim  # noqa: E402


@st.cache_data
def load() -> dict:
    """Saved passages and verdicts."""
    with gzip.open(Path(__file__).with_name("verdicts.json.gz"), "rt") as f:
        return json.load(f)


def display(verdict: dict, passages: dict) -> None:
    """Show one saved verdict."""
    show(SimpleNamespace(**{**verdict, "passages": [{"id": i, **passages[i]} for i in verdict["passages"]],
                            "retrieval_ms": 0, "verification_ms": 0}))


def browse(verdicts: list[dict], passages: dict) -> None:
    """Pick a test claim and see the answer of the model."""
    left, right = st.columns(2)
    names = sorted({v["claim"].split("'s ")[0].removeprefix("In ") for v in verdicts})
    company = left.selectbox("Company", ["All 35 companies", *names], index=names.index("Aon") + 1 if "Aon" in names else 0)
    kind = right.selectbox("Claims", ["Everything", "Where the model is wrong", "Where it can't say"])
    kept = [v for v in verdicts if (company not in names or v["claim"].startswith(f"In {company}'s "))
            and (kind != "Where the model is wrong" or v["label"] not in ("UNSURE", v["truth"]))
            and (kind != "Where it can't say" or v["label"] == "UNSURE")]
    if not kept:
        st.warning("Nothing here. Try another company.")
        return
    index = st.selectbox(f"Claim to check ({len(kept):,})", range(len(kept)), format_func=lambda i: kept[i]["claim"],
                         index=next((i for i, v in enumerate(kept) if v["claim"] == FIRST), 0))
    verdict = kept[index]
    if st.button("Check the claim", type="primary"):
        st.session_state.checked = verdict["claim"]
    if st.session_state.get("checked") == verdict["claim"]:
        show_claim(verdict["claim"], verdict["claimed"])
        display(verdict, passages)
        st.caption(f"Answer key of the dataset: this claim is {'true' if verdict['truth'] == 'SUPPORTED' else 'false'}.")


def main() -> None:
    """Page layout."""
    setup("Pick a sentence with a number about a company. The model opens the annual reports, redoes the math and shows "
          "its work.")
    data = load()
    test, about = st.tabs(["Test the model", "How it works"])
    with test:
        browse(data["verdicts"], data["passages"])
    with about:
        st.markdown(
            "The model has 1.7 billion parameters, which is small. Asked *true or false?*, it does no better than a coin. "
            "So it is not allowed to answer: it looks for the evidence in 77,990 passages, writes five possible calculations, "
            "and a plain calculator does the rest.\n\n"
            "It gets **85%** of these 1,612 claims right when it has to answer every time. It never saw these companies in "
            "training.\n\n"
            "This page shows its saved answers, because free hosting has no room for the model. The full version, which checks "
            "your own sentences, is in the "
            "[repository](https://github.com/adrienlabergere-creator/financial-claim-verification). "
            "The claims come from the FinQA dataset, and its answer key is wrong now and then.")


if __name__ == "__main__":
    main()
