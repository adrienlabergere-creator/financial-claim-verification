"""Streamlit demo. Run with: streamlit run app.py"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.display import show
from src.inference import ClaimVerifier, InvalidClaim, Settings

ROOT = Path(__file__).parent
EXAMPLES = json.loads((ROOT / "configs" / "examples.json").read_text())


@st.cache_resource(show_spinner="Loading the reports and the model…")
def load_verifier() -> ClaimVerifier:
    """Load the pipeline once per server."""
    path = ROOT / "configs" / "inference.json"
    return ClaimVerifier(Settings(**json.loads(path.read_text())) if path.exists() else Settings())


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
            st.dataframe(table, width="stretch")
            st.download_button("Download the results", table.to_csv(index=False), "verdicts.csv", "text/csv")


if __name__ == "__main__":
    main()
