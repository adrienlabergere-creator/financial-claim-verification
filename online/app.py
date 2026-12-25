"""Online version of the demo: play against the saved answers of the final system.

Free hosting has too little memory for the language model, so this page shows its saved answers on
the test claims. The full demo, which checks any claim, is app.py. Run: streamlit run online/app.py
"""

from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.display import part, setup, show, show_claim  # noqa: E402


@st.cache_data
def load() -> dict:
    """Saved passages and verdicts."""
    with gzip.open(Path(__file__).with_name("verdicts.json.gz"), "rt") as f:
        return json.load(f)


def display(verdict: dict, passages: dict) -> None:
    """Show one saved verdict."""
    show(SimpleNamespace(**{**verdict, "passages": [{"id": i, **passages[i]} for i in verdict["passages"]],
                            "retrieval_ms": 0, "verification_ms": 0}))


def deal(verdicts: list[dict]) -> None:
    """Draw a new claim."""
    st.session_state.update(card=random.randrange(len(verdicts)), guess=None)


def answer(guess: str, verdict: dict) -> None:
    """Keep the guess of the player and count the points."""
    state = st.session_state
    state.guess = guess
    state.you += guess == verdict["truth"]
    state.model += verdict["label"] == verdict["truth"]


def play(verdicts: list[dict], passages: dict) -> None:
    """The player bets first, then the model answers."""
    state = st.session_state
    if "card" not in state:
        state.update(you=0, model=0)
        deal(verdicts)
    verdict = verdicts[state.card]
    show_claim(verdict["claim"], verdict["claimed"])
    if state.guess is None:
        left, right, skip = st.columns([2, 2, 1.4])
        left.button("I say it's true", on_click=answer, args=("SUPPORTED", verdict), width="stretch", type="primary")
        right.button("I say it's false", on_click=answer, args=("REFUTED", verdict), width="stretch", type="primary")
        skip.button("Another one", on_click=deal, args=(verdicts,), width="stretch")
        return
    truth = "true" if verdict["truth"] == "SUPPORTED" else "false"
    won = state.guess == verdict["truth"]
    part(f"{'Well done' if won else 'Missed'}: this claim is {truth}. You {state.you}, model {state.model}.")
    st.button("Next claim", on_click=deal, args=(verdicts,), type="primary")
    display(verdict, passages)


def browse(verdicts: list[dict], passages: dict) -> None:
    """Every test claim, with filters."""
    left, right = st.columns(2)
    names = sorted({v["claim"].split("'s ")[0].removeprefix("In ") for v in verdicts})
    company = left.selectbox("Company", ["All 35 companies", *names])
    kind = right.selectbox("Show", ["Everything", "Where the model is wrong", "Where it can't say"])
    kept = [v for v in verdicts if (company not in names or v["claim"].startswith(f"In {company}'s "))
            and (kind != "Where the model is wrong" or v["label"] not in ("UNSURE", v["truth"]))
            and (kind != "Where it can't say" or v["label"] == "UNSURE")]
    if not kept:
        st.warning("Nothing here. Try another company.")
        return
    index = st.selectbox(f"{len(kept):,} claims", range(len(kept)), format_func=lambda i: kept[i]["claim"])
    verdict = kept[index]
    show_claim(verdict["claim"], verdict["claimed"])
    st.caption(f"Answer key: {'true' if verdict['truth'] == 'SUPPORTED' else 'false'}")
    display(verdict, passages)


def main() -> None:
    """Page layout."""
    setup("Companies love a good number. Half of these claims about their annual reports are false. "
          "Place your bet, then let a small language model redo the math.")
    data = load()
    game, every, about = st.tabs(["Beat the model", "All the claims", "How it works"])
    with game:
        play(data["verdicts"], data["passages"])
    with every:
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
