"""Streamlit demo. Run with: streamlit run app.py"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.calculator import claimed_number
from src.display import setup, show, show_claim
from src.inference import ClaimVerifier, InvalidClaim, Settings
from src.own_report import OwnReport, read_pages

ROOT = Path(__file__).parent
EXAMPLES = json.loads((ROOT / "configs" / "examples.json").read_text())


@st.cache_resource(show_spinner="Loading the reports and the model…")
def load_verifier() -> ClaimVerifier:
    """Load the pipeline once per server."""
    path = ROOT / "configs" / "inference.json"
    return ClaimVerifier(Settings(**json.loads(path.read_text())) if path.exists() else Settings())


def main() -> None:
    """Page layout."""
    setup("Give it a sentence with a number about a company. It opens the annual reports, redoes the math and shows its work.")
    try:
        verifier = load_verifier()
    except FileNotFoundError as error:
        st.error(f"Missing file: {error.filename}. See the installation steps in README.md.")
        st.stop()
    one, own, many, about = st.tabs(["One claim", "Your own report", "A file of claims", "About the system"])
    with one:
        choice = st.selectbox("Examples", ["Write my own", *EXAMPLES])
        text = st.text_area("Claim", value=EXAMPLES.get(choice, ""), key=f"claim-{choice}",
                            placeholder="In Apple's 2014 annual report, …")
        if st.button("Check the claim", type="primary"):
            answer(verifier, text)
    with own:
        own_report(verifier)
    with about:
        describe(verifier)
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
            st.dataframe(table, width="stretch")
            st.download_button("Download the results", table.to_csv(index=False), "verdicts.csv", "text/csv")


def answer(verifier: ClaimVerifier, text: str, report: OwnReport | None = None) -> None:
    """Check a claim and show the verdict, or explain why it cannot be checked."""
    try:
        with st.spinner("Opening the reports…"):
            verdict = verifier.check(text, report)
        show_claim(verdict.claim, claimed_number(verdict.claim))
        show(verdict)
    except InvalidClaim as error:
        st.warning(str(error))


def own_report(verifier: ClaimVerifier) -> None:
    """Check a claim in a report given by the user, a recent one for example."""
    upload = st.file_uploader("PDF or text file. Without a file, it uses the example: Apple's results for 2025.", type=["pdf", "txt"])
    path = ROOT / "data" / "recent" / "apple_2025.txt"
    data, name = (upload.getvalue(), upload.name) if upload else (path.read_bytes(), path.name)
    title = st.text_input("Company and year", value="" if upload else "Apple 2025", placeholder="Apple 2025", key=f"title-{name}")
    text = st.text_area("What do you want to check?", key=f"own-{name}", placeholder="Net sales grew by 5% between 2024 and 2025.",
                        value="" if upload else "Apple's operating income grew by 8.0% between 2024 and 2025.")
    if not st.button("Check it in this report", type="primary"):
        return
    try:
        with st.spinner("Reading the report…"):
            report = index(verifier, data, name, title or name)
    except Exception as error:  # damaged, scanned or protected files
        st.warning(f"This file cannot be read: {error}")
        return
    st.caption(f"{len(report.passages):,} sentences and table rows with numbers found in this report.")
    answer(verifier, text, report)


@st.cache_resource(show_spinner=False, max_entries=4)
def index(_verifier: ClaimVerifier, data: bytes, name: str, title: str) -> OwnReport:
    """Read and index a report once."""
    return _verifier.read(read_pages(data, name), title)


def describe(verifier: ClaimVerifier) -> None:
    """Size of the model, companies covered and rule for abstaining."""
    left, right = st.columns(2)
    left.metric("Model size", f"{verifier.size_mb:.0f} MB")
    right.metric("Passages searched", f"{len(verifier.passages):,}")
    st.write(f"Below {verifier.settings.threshold:.0%} confidence, it says that it can't say.")
    st.selectbox("Companies it knows", verifier.companies)


if __name__ == "__main__":
    main()
