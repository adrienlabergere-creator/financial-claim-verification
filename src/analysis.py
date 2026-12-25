"""Turn the saved predictions into result tables, significance tests, error categories and figures.

Usage: python -m src.analysis --runs results/runs
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

from src.calculator import agreement, canonical_program, check
from src.candidates import accuracy, best_share, decide
from src.evaluation import (coverage_at_risk, expected_calibration_error, fit_reliability, fit_temperature, holm, macro_f1,
                            mcnemar, paired_bootstrap, reliability)
from src.preprocessing import PROCESSED, load_jsonl
from src.programs import execute, parse_program

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {
    "missing_evidence": "Evidence not retrieved",
    "invalid_calculation": "No valid calculation",
    "wrong_values": "Wrong values picked",
    "wrong_order": "Right values, wrong order or base",
    "wrong_operation": "Right values, wrong operation",
    "unlikely": "Right calculation found, judged unlikely",
    "same_result": "Correct calculation, comparison or label problem",
}
NAMES = {
    "claim_only": "Claim only (logistic regression)",
    "number_search": "Number search (no model)",
    "modernbert_gold_s0": "ModernBERT, trained on gold evidence",
    "modernbert_retrieved_s0": "ModernBERT, True/False",
    "qwen_zeroshot_s0": "Qwen3 zero-shot, True/False",
    "qwen_retrieved_s0": "Qwen3 fine-tuned, True/False",
    "calculator_zeroshot_s0": "Qwen3 zero-shot + calculator",
    "calculator_retrieved_s0": "Qwen3 fine-tuned + calculator",
    "final": "Same, 5 calculations per claim",
}
MAIN = "calculator_retrieved_s0"


def rescore(rows: list[dict], split: str, units: bool = True) -> list[dict]:
    """Decide again from the saved calculations, so that every run uses the same comparison rule."""
    claims = {c["id"]: c["claim"] for c in load_jsonl(f"claims_{split}")}
    results = [check(claims[r["id"]], r["program"], units) for r in rows]
    return [{**r, "prediction": int(bool(x.supported)), "valid": x.supported is not None, "computed": x.computed}
            for r, x in zip(rows, results)]


def load_candidates(folder: Path, split: str, mode: str, passages: int, units: bool = True) -> list[dict] | None:
    """Saved candidate calculations with the share of probability that confirms each claim."""
    path = folder / f"{split}_{mode}_{passages}.json"
    if not path.exists():
        return None
    claims = {c["id"]: c["claim"] for c in load_jsonl(f"claims_{split}")}
    return [{**r, "agreement": agreement(claims[r["id"]], r["candidates"], units),
             "first": check(claims[r["id"]], r["candidates"][0][0], units).supported}
            for r in json.loads(path.read_text())["rows"]]


def final_run(rows: list[dict], share: float, split: str) -> dict:
    """Predictions of the final system; the confidence is the probability of the calculations behind the verdict."""
    claims = {c["id"]: c["claim"] for c in load_jsonl(f"claims_{split}")}
    supported, out = decide(rows, share), []
    for row, answer in zip(rows, supported):
        checked = [(program, p, check(claims[row["id"]], program)) for program, p in row["candidates"]]
        behind = [x for x in checked if x[2].supported is not None and x[2].supported == bool(answer)]
        program, _, result = behind[0] if behind else checked[0]
        out.append({"id": row["id"], "label": row["label"], "prediction": int(answer), "program": program,
                    "computed": result.computed, "valid": result.supported is not None,
                    "probability": sum(p for _, p, _ in behind), "candidates": row["candidates"]})
    return {"ids": [r["id"] for r in out], "labels": np.array([r["label"] for r in out]),
            "predictions": np.array([r["prediction"] for r in out]),
            "confidence": np.array([r["probability"] for r in out]), "rows": out}


def analyse_candidates(folder: Path) -> tuple[dict, dict[str, dict]]:
    """Choose the number of passages and the share on dev; return the table and the final runs."""
    table: dict = {"dev": {}, "test": {}}
    for passages in (5, 10, 20):
        for units in (False, True):
            rows = load_candidates(folder, "dev", "retrieved", passages, units)
            if rows is not None:
                share = best_share(rows)
                table["dev"][f"{passages}{' units' if units else ''}"] = {
                    "one": accuracy(rows, None), "several": accuracy(rows, share), "share": share}
    settings = {k: v for k, v in table["dev"].items() if k.endswith("units")}
    chosen = max(settings, key=lambda k: settings[k]["several"])
    passages, share, runs = int(chosen.split()[0]), settings[chosen]["share"], {}
    dev = final_run(load_candidates(folder, "dev", "retrieved", passages), share, "dev")
    curves = fit_reliability(dev["confidence"], dev["predictions"] == 1, dev["predictions"] == dev["labels"])
    table["chosen"] = {"passages": passages, "share": share, "reliability": curves}
    for k in (5, 10, 20):
        for units in (False, True):
            rows = load_candidates(folder, "test", "retrieved", k, units)
            if rows is not None:
                key = f"{k}{' units' if units else ''}"
                table["test"][key] = {"one": accuracy(rows, None), "several": accuracy(rows, table["dev"][key]["share"])}
    for split, mode, k in (("dev", "retrieved", passages), ("test", "retrieved", passages), ("test", "gold", 10)):
        rows = load_candidates(folder, split, mode, k)
        if rows is not None:
            run = final_run(rows, share, split)
            run["confidence"] = reliability(run["confidence"], run["predictions"] == 1, curves)
            runs[f"{split}_{mode}"] = run
    return table, runs


def load_run(folder: Path, split: str, mode: str) -> dict | None:
    """Predictions of a run in one evaluation setting, aligned on claim ids."""
    if (folder / f"{split}_{mode}.json").exists():
        rows = rescore(json.loads((folder / f"{split}_{mode}.json").read_text())["rows"], split)
        return {"ids": [r["id"] for r in rows], "labels": np.array([r["label"] for r in rows]),
                "predictions": np.array([r["prediction"] for r in rows]),
                "confidence": np.array([r["probability"] if r["valid"] else 0.0 for r in rows]), "rows": rows}
    if (folder / f"{split}_{mode}.npz").exists():
        z = np.load(folder / f"{split}_{mode}.npz")
        p = softmax(z["logits"], axis=1)
        return {"ids": z["ids"].tolist(), "labels": z["labels"], "predictions": p.argmax(1), "confidence": p.max(1),
                "logits": z["logits"], "rows": None}
    return None


def operands(program: str) -> Counter:
    """Absolute values used by a program, without references and constants."""
    return Counter(a.replace("$", "").replace(" ", "").lstrip("-") for step in parse_program(program) for a in step[1:]
                   if not a.startswith(("#", "const_")))


def same_value(program: str, target: str) -> bool:
    """Whether two calculations give the same result."""
    try:
        a, b = execute(parse_program(program)), execute(parse_program(target))
    except (ValueError, ZeroDivisionError, IndexError, OverflowError):
        return False
    return abs(a - b) <= 1e-3 * abs(b)


def categorise(claim: dict, row: dict, target: str, shown: list[str] | None) -> str:
    """Cause of one calculator error, from the first stage that failed."""
    if not row["valid"]:
        return "invalid_calculation" if shown is None or set(claim["evidence"]) <= set(shown) else "missing_evidence"
    if same_value(row["program"], target):
        return "same_result"
    if row["label"] and any(same_value(program, target) for program, _ in row.get("candidates", [])):
        return "unlikely"
    if operands(row["program"]) != operands(target):
        return "missing_evidence" if shown is not None and not set(claim["evidence"]) <= set(shown) else "wrong_values"
    same_operations = [s[0] for s in parse_program(row["program"])] == [s[0] for s in parse_program(target)]
    return "wrong_order" if same_operations else "wrong_operation"


def analyse_errors(run: dict, claims: dict[str, dict], shown: dict[str, list[str]] | None, passages: int = 10) -> dict:
    """Categorise every error of a calculator run and give the accuracy by subgroup."""
    true = {c["pair_id"]: c["claim"] for c in claims.values() if c["label"] == "SUPPORTED"}
    errors, groups = [], {}
    for row in run["rows"]:
        claim = claims[row["id"]]
        correct = row["prediction"] == row["label"]
        for name in (f"error type: {claim['error'] or 'none (true claim)'}", f"steps: {min(claim['n_steps'], 3)}{'+' if claim['n_steps'] > 2 else ''}",
                     f"evidence passages: {min(len(claim['evidence']), 3)}{'+' if len(claim['evidence']) > 2 else ''}"):
            groups.setdefault(name, []).append(correct)
        if not correct:
            target = canonical_program(true[claim["pair_id"]], claim["program"])
            errors.append({"id": row["id"], "claim": claim["claim"], "label": claim["label"], "claim_error": claim["error"],
                           "predicted": row["program"], "expected": target, "computed": row["computed"],
                           "category": categorise(claim, row, target, shown and shown[row["id"]][:passages])})
    counts = Counter(e["category"] for e in errors)
    return {"n": len(errors), "categories": {k: counts.get(k, 0) for k in CATEGORIES},
            "by_group": {k: {"n": len(v), "accuracy": round(float(np.mean(v)), 4)} for k, v in sorted(groups.items())},
            "errors": errors}


def summarise(run: dict, dev: dict | None) -> dict:
    """Quality, calibration and selective-prediction metrics."""
    correct, confidence = run["predictions"] == run["labels"], run["confidence"]
    out = {"n": len(correct), "accuracy": round(float(correct.mean()), 4),
           "macro_f1": round(macro_f1(run["labels"], run["predictions"]), 4),
           "coverage_at_5pct_risk": round(coverage_at_risk(confidence, correct), 4),
           "coverage_at_10pct_risk": round(coverage_at_risk(confidence, correct, 0.10), 4)}
    if "logits" in run and dev is not None:
        t = fit_temperature(dev["logits"], dev["labels"])
        out |= {"temperature": round(t, 3), "ece_before": round(expected_calibration_error(confidence, correct), 4),
                "ece_after": round(expected_calibration_error(softmax(run["logits"] / t, axis=1).max(1), correct), 4)}
    return out


def figures(tables: dict, runs: dict, errors: dict, out: Path) -> None:
    """Accuracy bars, error categories and risk-coverage curves."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
    names = [n for n in NAMES if "test_retrieved" in tables.get(n, {})]
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(names) + 1.2))
    for k, (mode, colour) in enumerate((("test_gold", "#9bb8d3"), ("test_retrieved", "#1f4e79"))):
        place = np.array([(i + 0.2 - 0.4 * k, 100 * tables[n][mode]["accuracy"]) for i, n in enumerate(names) if mode in tables[n]])
        bars = ax.barh(place[:, 0], place[:, 1], 0.38, color=colour,
                       label="Gold evidence" if k == 0 else "Retrieved evidence")
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.axvline(50, color="#777777", lw=1, ls="--")
    ax.set(yticks=range(len(names)), yticklabels=[NAMES[n] for n in names], xlim=(0, 105), xlabel="Test accuracy (%), dashed line: chance")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncols=2)
    fig.savefig(out / "accuracy.png", bbox_inches="tight")
    for name, result in errors.items():
        kept = [(CATEGORIES[k], v) for k, v in result["categories"].items()]
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        ax.bar_label(ax.barh([k for k, _ in kept], [v for _, v in kept], color="#1f4e79"), padding=2)
        ax.invert_yaxis()
        ax.set(xlabel=f"Number of errors (total {result['n']})")
        fig.savefig(out / f"errors_{name}.png", bbox_inches="tight")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for name in ("calculator_zeroshot_s0", MAIN, "final"):
        if name not in runs:
            continue
        run = runs[name]
        correct = (run["predictions"] == run["labels"])[np.argsort(-run["confidence"], kind="stable")]
        n = np.arange(1, len(correct) + 1)
        ax.plot(100 * n[20:] / len(correct), 100 * np.cumsum(~correct)[20:] / n[20:], label=NAMES[name])
    ax.axhline(5, color="#777777", lw=1, ls="--")
    ax.set(xlabel="Claims answered (%)", ylabel="Error rate (%)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "risk_coverage.png", bbox_inches="tight")
    plt.close("all")


def main() -> None:
    """Write results/summary.json, results/errors_*.json and results/figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    args = parser.parse_args()
    out = ROOT / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    claims = {c["id"]: c for c in load_jsonl("claims_test")}
    shown = json.loads((PROCESSED / "retrieved_test.json").read_text())
    folders = sorted(p for p in Path(args.runs).iterdir() if (p / "report.json").exists())
    tables, tested, errors = {}, {}, {}
    for folder in folders:
        tables[folder.name] = {}
        for split in ("dev", "test", "findver"):
            for mode in ("none", "gold", "retrieved"):
                run = load_run(folder, split, mode)
                if run is None:
                    continue
                dev = load_run(folder, "dev", mode if split != "findver" else "retrieved") if run["rows"] is None else None
                tables[folder.name][f"{split}_{mode}"] = summarise(run, dev)
                if (split, mode) == ("test", "retrieved") and folder.name in NAMES:
                    tested[folder.name] = run
                if split == "test" and run["rows"] is not None and mode != "none" and folder.name == MAIN:
                    errors[f"{folder.name}_{mode}"] = analyse_errors(run, claims, shown if mode == "retrieved" else None)
    ablation = {}
    if (Path(args.runs) / f"{MAIN}_candidates").exists():
        ablation, finals = analyse_candidates(Path(args.runs) / f"{MAIN}_candidates")
        tables["final"] = {key: summarise(run, None) for key, run in finals.items()}
        for key, mode in (("test_retrieved", "retrieved"), ("test_gold", "gold")):
            if key in finals:
                errors[f"final_{mode}"] = analyse_errors(finals[key], claims, shown if mode == "retrieved" else None,
                                                         ablation["chosen"]["passages"])
        if "test_retrieved" in finals:
            tested["final"] = finals["test_retrieved"]
    comparisons, best = [], max(tested, key=lambda n: tables[n]["dev_retrieved"]["accuracy"], default=None)
    for name, run in tested.items():
        if name == best:
            continue
        assert run["ids"] == tested[best]["ids"]
        a, b = tested[best]["predictions"] == run["labels"], run["predictions"] == run["labels"]
        gap, low, high = paired_bootstrap(a, b, np.array([claims[i]["company"] for i in run["ids"]]))
        comparisons.append({"a": best, "b": name, "gap": round(gap, 4), "ci95": [round(low, 4), round(high, 4)], **mcnemar(a, b)})
    for c, p in zip(comparisons, holm([c["p"] for c in comparisons])):
        c["p_holm"] = p
    summary = {"tables": tables, "best_on_dev": best, "comparisons": comparisons, "candidates": ablation,
               "errors": {k: {x: v[x] for x in ("n", "categories", "by_group")} for k, v in errors.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, result in errors.items():
        (out / f"errors_{name}.json").write_text(json.dumps(result["errors"], indent=1))
    figures(tables, tested, errors, out / "figures")
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
