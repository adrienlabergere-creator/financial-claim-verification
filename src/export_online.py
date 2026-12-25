"""Save what the online demo needs: the verdict of the final system on every test claim.

Usage: python -m src.export_online
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from src.calculator import check
from src.evaluation import reliability
from src.inference import explain
from src.preprocessing import PROCESSED, load_jsonl

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Write online/verdicts.json.gz."""
    settings = json.loads((ROOT / "configs" / "inference.json").read_text())
    saved = ROOT / "results" / "runs" / "calculator_retrieved_s0_candidates" / f"test_retrieved_{settings['top_k']}.json"
    claims, corpus = {c["id"]: c for c in load_jsonl("claims_test")}, {p["id"]: p for p in load_jsonl("corpus")}
    ranked = json.loads((PROCESSED / "retrieved_test.json").read_text())
    passages, verdicts = {}, []
    for row in json.loads(saved.read_text())["rows"]:
        claim = claims[row["id"]]
        checked = [(program, p, check(claim["claim"], program)) for program, p in row["candidates"]]
        valid = sum(p for _, p, r in checked if r.supported is not None)
        share = sum(p for _, p, r in checked if r.supported) / valid if valid else None
        supported = share is not None and share >= settings["share"]
        behind = [c for c in checked if c[2].supported is not None and c[2].supported == supported]
        program, _, result = behind[0] if behind else checked[0]
        confidence = float(reliability(np.array(sum(p for _, p, _ in behind)), np.array(supported), settings["reliability"]))
        unsure = share is None or confidence < settings["threshold"]
        shown = ranked[row["id"]][:settings["top_k"]]
        passages.update({i: {"title": corpus[i]["title"], "text": corpus[i]["text"]} for i in shown})
        verdicts.append({
            "claim": claim["claim"], "company": claim["company"], "truth": claim["label"],
            "label": "UNSURE" if unsure else "SUPPORTED" if supported else "REFUTED", "confidence": round(confidence, 3),
            "program": program, "steps": explain(program), "claimed": result.claimed, "computed": result.computed,
            "passages": shown, "candidates": [{"steps": explain(x), "probability": round(p, 4), "computed": r.computed,
                                               "confirms": r.supported} for x, p, r in checked]})
    with gzip.open(ROOT / "online" / "verdicts.json.gz", "wt") as f:
        json.dump({"passages": passages, "verdicts": verdicts}, f)
    print(len(verdicts), "verdicts")


if __name__ == "__main__":
    main()
