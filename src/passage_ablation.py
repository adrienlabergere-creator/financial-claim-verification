"""How many passages should the calculator verifier read? The number is chosen on dev.

Reuses the adapters of a finished run, so nothing is trained again. Every setting is evaluated on
dev; only the best one is then evaluated on test, unless it is the setting of the original run.

Usage: python -m src.passage_ablation --run results/runs/calculator_retrieved_s0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from src.train_calculator import ProgramWriter, evaluate
from src.training import ROOT


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--run", required=True, help="folder of a finished calculator run")
    parser.add_argument("--passages", type=int, nargs="+", default=[3, 5, 15, 20])
    parser.add_argument("--max-length", type=int, default=2560, help="room for more passages")
    args = parser.parse_args()
    settings, run = yaml.safe_load(Path(args.config).read_text()), Path(args.run)
    cfg, trained_with = settings["qwen"], settings["data"]["top_k"]
    out = run.parent / f"{run.name}_passages"
    out.mkdir(exist_ok=True)
    model = ProgramWriter(cfg["name"], args.max_length, cfg["lora_rank"], cfg["load_in_4bit"])
    if torch.cuda.is_available() and not cfg["load_in_4bit"]:
        model.cuda()
    model.model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"), strict=False)

    def score(split: str, passages: int) -> dict:
        """Evaluate one setting, or read it if it is already saved."""
        path = run / f"{split}_retrieved.json" if passages == trained_with else out / f"{split}_{passages}.json"
        if not path.exists():
            path.write_text(json.dumps(evaluate(model, split, "retrieved", passages, 16, None)))
        scores = json.loads(path.read_text())["scores"]
        print(split, "passages", passages, scores, flush=True)
        return scores

    dev = {k: score("dev", k) for k in sorted({*args.passages, trained_with}, reverse=True)}
    best = max(dev, key=lambda k: dev[k]["accuracy"])
    report = {"dev": dev, "best_on_dev": best, "test": {k: score("test", k) for k in sorted({best, trained_with})}}
    (out / "passages.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
