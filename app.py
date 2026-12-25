"""Streamlit demo. Run with: streamlit run app.py"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src.inference import ClaimVerifier, InvalidClaim, Settings, Verdict
from src.retrieval import tokenize

ROOT = Path(__file__).parent
COLOURS = {"SUPPORTED": "#1a7f4b", "REFUTED": "#b3372f", "UNSURE": "#8a6d1d"}
SENTENCES = {"SUPPORTED": "The calculation confirms the claimed number.",
             "REFUTED": "The calculation gives another number than the claim.",
             "UNSURE": "The model is not sure enough. A person should check."}
EXAMPLES = json.loads((ROOT / "configs" / "examples.json").read_text())


@st.cache_resource(show_spinner="Loading the reports and the model…")
def load_verifier() -> ClaimVerifier:
    """Load the pipeline once per server."""
    path = ROOT / "configs" / "inference.json"
    return ClaimVerifier(Settings(**json.loads(path.read_text())) if path.exists() else Settings())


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
                     hide_index=True, use_container_width=True)
    st.subheader("Evidence read by the model")
    for rank, passage in enumerate(verdict.passages, 1):
        kind = "table row" if "#table_" in passage["id"] else "sentence"
        page = passage["id"].split("page_")[1].split(".")[0]
        st.markdown(f"**{rank}. {passage['title']}**, page {page}, {kind}<br>{highlight(passage['text'], verdict.claim, verdict.program)}",
                    unsafe_allow_html=True)


def main() -> None:
    """Page layout."""
    st.set_page_config(page_title="Financial claim verification", page_icon="🔎")
    st.title("Financial claim verification")
    st.write("Checks a numerical claim against company annual reports, and shows the evidence.")
    try:
        verifier = load_verifier()
    except FileNotFoundError as error:
        st.error(f"Missing file: {error.filename}. See the installation steps in README.md.")
        st.stop()
    with st.sidebar:
        st.header("System")
        st.metric("Verifier size", f"{verifier.size_mb:.0f} MB")
        st.metric("Passages searched", f"{len(verifier.passages):,}")
        st.write(f"The system answers *Unsure* below {verifier.settings.threshold:.0%} confidence.")
        st.selectbox("Companies covered", verifier.companies)
    one, many = st.tabs(["One claim", "A file of claims"])
    with one:
        choice = st.selectbox("Examples", ["Write my own", *EXAMPLES])
        text = st.text_area("Claim", value=EXAMPLES.get(choice, ""), key=f"claim-{choice}",
                            placeholder="In Apple's 2014 annual report, …")
        if st.button("Check the claim", type="primary"):
            try:
                with st.spinner("Reading the reports…"):
                    show(verifier.check(text))
            except InvalidClaim as error:
                st.warning(str(error))
    with many:
        upload = st.file_uploader("Text file with one claim per line (50 at most)", type=["txt"])
        if upload is not None:
            try:
                claims = [c for c in upload.getvalue().decode("utf-8").splitlines() if c.strip()][:50]
            except UnicodeDecodeError:
                st.warning("This file is not UTF-8 text.")
                return
            rows, bar = [], st.progress(0.0)
            for i, claim in enumerate(claims, 1):
                try:
                    v = verifier.check(claim)
                    rows.append({"claim": claim, "verdict": v.label, "claimed": v.claimed, "computed": v.computed,
                                 "confidence": round(v.confidence, 3)})
                except InvalidClaim as error:
                    rows.append({"claim": claim, "verdict": f"not checked: {error}", "confidence": None})
                bar.progress(i / len(claims))
            table = pd.DataFrame(rows)
            st.dataframe(table, use_container_width=True)
            st.download_button("Download the results", table.to_csv(index=False), "verdicts.csv", "text/csv")


if __name__ == "__main__":
    main()
