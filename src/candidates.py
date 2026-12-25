"""Let the calculator verifier propose several calculations, and choose how to decide with them.

A single wrong calculation refutes a true claim. With several candidates, a claim is supported when
the calculations that confirm it hold a large enough share of the probability. The number of passages
and this share are chosen on dev; the test set is only scored with the chosen settings, and with the
number of passages used in training for comparison. Nothing is trained again.

Usage: python -m src.candidates --run results/runs/calculator_retrieved_s0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.calculator import agreement, check
from src.preprocessing import build_examples
from src.train_calculator import ProgramWriter
from src.training import ROOT

SHARES = np.round(np.arange(0.02, 0.81, 0.02), 2)


def decide(rows: list[dict], share: float) -> np.ndarray:
    """Whether each claim is supported by at least ``share`` of the probability."""
    return np.array([r["agreement"] is not None and r["agreement"] >= share for r in rows])


def accuracy(rows: list[dict], share: float | None) -> float:
    """Accuracy with a given share, or with the most likely calculation only (None)."""
    supported = np.array([bool(r["first"]) for r in rows]) if share is None else decide(rows, share)
    return round(float((supported == np.array([r["label"] == 1 for r in rows])).mean()), 4)


def best_share(rows: list[dict]) -> float:
    """Share with the best accuracy; the middle one when several are equal."""
    scores = np.array([accuracy(rows, s) for s in SHARES])
    return float(np.median(SHARES[scores == scores.max()]))


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--run", required=True, help="folder of a finished calculator run")
    parser.add_argument("--passages", type=int, nargs="+", default=[20, 10, 5])
    parser.add_argument("--beams", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2560, help="room for more passages")
    parser.add_argument("--limit", type=int, help="use a few claims only (smoke test)")
    args = parser.parse_args()
    settings, run = yaml.safe_load(Path(args.config).read_text()), Path(args.run)
    cfg, trained_with = settings["qwen"], settings["data"]["top_k"]
    out = run.parent / f"{run.name}_candidates"
    out.mkdir(exist_ok=True)
    model = ProgramWriter(cfg["name"], args.max_length, cfg["lora_rank"], cfg["load_in_4bit"])
    if torch.cuda.is_available() and not cfg["load_in_4bit"]:
        model.cuda()
    model.model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"), strict=False)
    if not cfg["load_in_4bit"]:
        model.model = model.model.merge_and_unload()  # faster than applying the adapters at each step

    def write(split: str, mode: str, passages: int) -> list[dict]:
        """Candidates of a split, or those already saved."""
        path = out / f"{split}_{mode}_{passages}.json"
        if not path.exists():
            examples, start = build_examples(split, mode, passages, limit=args.limit), time.perf_counter()
            found = model.write_many(examples, args.batch_size, args.beams)
            ms = 1000 * (time.perf_counter() - start) / len(examples)
            path.write_text(json.dumps({"ms_per_claim": round(ms, 1), "rows": [
                {"id": e.id, "label": e.label, "candidates": c, "agreement": agreement(e.claim, c),
                 "first": check(e.claim, c[0][0]).supported} for e, c in zip(examples, found)]}))
        return json.loads(path.read_text())["rows"]

    report: dict = {"beams": args.beams, "dev": {}, "test": {}}
    for passages in args.passages:
        rows = write("dev", "retrieved", passages)
        share = best_share(rows)
        report["dev"][passages] = {"first": accuracy(rows, None), "share": share, "several": accuracy(rows, share)}
        print("dev", passages, report["dev"][passages], flush=True)
    best = max(report["dev"], key=lambda k: report["dev"][k]["several"])
    report["chosen"] = {"passages": best, "share": report["dev"][best]["share"]}
    for mode, passages in dict.fromkeys([("retrieved", best), ("retrieved", trained_with), ("gold", trained_with)]):
        rows, share = write("test", mode, passages), report["dev"][best if mode == "gold" else passages]["share"]
        report["test"][f"{mode}_{passages}"] = {"first": accuracy(rows, None), "share": share, "several": accuracy(rows, share)}
        print("test", mode, passages, report["test"][f"{mode}_{passages}"], flush=True)
    (out / "candidates.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
