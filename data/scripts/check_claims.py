"""Quality checks on the generated claims: leakage, balance, claim-only shortcuts.

Usage: python -m data.scripts.check_claims
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

PROCESSED = Path(__file__).resolve().parents[1] / "processed"


def load(name: str) -> list[dict]:
    """Read a processed JSONL file."""
    return [json.loads(line) for line in open(PROCESSED / f"{name}.jsonl")]


def claimed_number(claim: dict) -> str:
    """The number asserted by a claim (first one for 'x% of ...', otherwise the last value)."""
    body = claim["claim"].split(" annual report, ", 1)[1].rstrip(".")
    pattern = r"-?\d[\d,]*(?:\.\d+)?%?"
    m = re.match(rf"(?:.*, )?({pattern}) of ", body) or re.search(rf"by ({pattern})", body)
    return m[1] if m else re.findall(pattern, body)[-1]


def numeric_features(claims: list[dict]) -> np.ndarray:
    """Surface features of the asserted number and of the wording."""
    out = []
    for c in claims:
        s = claimed_number(c)
        v = float(s.strip("%").replace(",", ""))
        digits = re.sub(r"\D", "", s).lstrip("0") or "0"
        out.append([np.log10(abs(v) + 1e-6), v < 0, "%" in s, len(digits), int(digits[0]), int(digits[-1]),
                    len(s.split(".")[1].strip("%")) if "." in s else 0, "decrease" in c["claim"],
                    "increase" in c["claim"], "decline" in c["claim"], "growth" in c["claim"], abs(v) > 100])
    return np.array(out, float)


def main() -> None:
    """Run all checks and store them in checks.json."""
    splits = {s: load(f"claims_{s}") for s in ("train", "dev", "test")}
    corpus = {p["id"]: p["text"] for p in load("corpus")}
    report: dict = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        for key in ("company", "page", "claim"):
            shared = {c[key] for c in splits[a]} & {c[key] for c in splits[b]}
            assert not shared, f"{key} shared by {a} and {b}: {shared}"
    report["shared_companies_pages_claims"] = 0
    for name, claims in splits.items():
        assert sum(c["label"] == "SUPPORTED" for c in claims) * 2 == len(claims)
        assert all(e in corpus for c in claims for e in c["evidence"])
    y = {s: np.array([c["label"] == "SUPPORTED" for c in v]) for s, v in splits.items()}
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True)
    text = {s: [c["claim"] for c in v] for s, v in splits.items()}
    num = {s: numeric_features(v) for s, v in splits.items()}
    x_train = hstack([word.fit_transform(text["train"]), char.fit_transform(text["train"]), csr_matrix(num["train"])])
    linear = LogisticRegression(max_iter=3000, C=1.0).fit(x_train.tocsr(), y["train"])
    trees = HistGradientBoostingClassifier(random_state=0).fit(num["train"], y["train"])
    for s in ("dev", "test"):
        x = hstack([word.transform(text[s]), char.transform(text[s]), csr_matrix(num[s])]).tocsr()
        for label, pred in (("words_and_number", linear.predict(x)), ("number_only", trees.predict(num[s]))):
            ok = int((pred == y[s]).sum())
            ci = binomtest(ok, len(pred)).proportion_ci()
            by_error = {e: round(float(np.mean([p == t for p, t, c in zip(pred, y[s], splits[s]) if c["error"] == e])), 3)
                        for e in sorted({c["error"] for c in splits[s] if c["error"]})}
            report[f"claim_only_{label}_{s}"] = {"accuracy": round(ok / len(pred), 3),
                                                 "ci95": [round(ci.low, 3), round(ci.high, 3)], "recall_by_error": by_error}
    pages: dict[str, str] = {}
    for pid, t in corpus.items():
        pages[pid.split("#")[0]] = pages.get(pid.split("#")[0], "") + " " + t.replace(",", "")
    for lab in ("SUPPORTED", "REFUTED"):
        sub = [c for c in splits["test"] if c["label"] == lab]
        hits = [bool(re.search(rf"(?<![\d.]){re.escape(claimed_number(c).replace(',', '').strip('-'))}(?![\d])", pages[c["page"]])) for c in sub]
        report[f"number_printed_on_page_{lab}"] = round(float(np.mean(hits)), 3)
    (PROCESSED / "checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
