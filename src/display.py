"""Shared display of a verdict, used by the demo (app.py) and by its online version (online/app.py)."""

from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING

import pandas as pd
import streamlit as st

from src.retrieval import tokenize

if TYPE_CHECKING:
    from src.inference import Verdict

COLOURS = {"SUPPORTED": "#1a7f4b", "REFUTED": "#b3372f", "UNSURE": "#8a6d1d"}
SENTENCES = {"SUPPORTED": "The calculation confirms the claimed number.",
             "REFUTED": "The calculation gives another number than the claim.",
             "UNSURE": "The model is not sure enough. A person should check."}


def highlight(text: str, claim: str, program: str) -> str:
    """Mark the words shared with the claim, and in green the numbers used in the calculation."""
    shared, used = set(tokenize(claim)), set(tokenize(program))
    out = []
    for piece in re.split(r"(\d[\d,]*(?:\.\d+)?|[A-Za-z&*]+)", text):
        token = tokenize(piece)
        safe = html.escape(piece)
        if re.match(r"\d", piece):
            safe = f"<b>{safe}</b>"
        if token and token[0] in used and re.match(r"\d", token[0]):
            safe = f"<span style='background:#bfe8cf;color:#0b3d22;padding:0 .2em'>{safe}</span>"
        elif token and token[0] in shared:
            safe = f"<mark>{safe}</mark>"
        out.append(safe)
    return "".join(out).replace("$", "&#36;")


def show(verdict: Verdict) -> None:
    """Display the verdict, its confidence and its evidence."""
    colour = COLOURS[verdict.label]
    st.markdown(f"<div style='border-left:6px solid {colour};padding:.4rem 1rem'><span style='color:{colour};"
                f"font-size:1.7rem;font-weight:700'>{verdict.label.capitalize()}</span><br>{SENTENCES[verdict.label]}</div>",
                unsafe_allow_html=True)
    left, right = st.columns(2)
    left.metric("Confidence", f"{verdict.confidence:.0%}", help="Estimated chance that this verdict is right")
    if verdict.verification_ms:
        right.metric("Time", f"{(verdict.retrieval_ms + verdict.verification_ms) / 1000:.1f} s",
                     help=f"Retrieval {verdict.retrieval_ms:.0f} ms, verification {verdict.verification_ms:.0f} ms")
    st.subheader("Calculation")
    if verdict.steps:
        value = verdict.computed if verdict.computed is not None else float("nan")
        unit = "%" if verdict.claimed.endswith("%") else ""
        st.code("\n".join([*verdict.steps, f"computed {value:,.2f}{unit}   |   claimed {verdict.claimed}"]), language=None)
    else:
        st.write("The model did not write a calculation that can be executed.")
    with st.expander("Other calculations considered"):
        st.dataframe(pd.DataFrame([{"calculation": "; ".join(c["steps"]) or "cannot be executed", "result": c["computed"],
                                    "confirms the claim": {True: "yes", False: "no", None: ""}[c["confirms"]],
                                    "probability": f"{c['probability']:.1%}"} for c in verdict.candidates]),
                     hide_index=True, width="stretch")
    st.subheader("Evidence read by the model")
    for rank, passage in enumerate(verdict.passages, 1):
        kind = "table row" if "#table_" in passage["id"] else "sentence"
        page = passage["id"].split("page_")[1].split(".")[0]
        st.markdown(f"**{rank}. {passage['title']}**, page {page}, {kind}<br>{highlight(passage['text'], verdict.claim, verdict.program)}",
                    unsafe_allow_html=True)
