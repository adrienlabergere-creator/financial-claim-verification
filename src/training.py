"""Fine-tune a verifier and store its predictions.

Usage:
    python -m src.training --model modernbert --seed 0
    python -m src.training --model qwen --zero-shot
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from models.advanced import build_verifier
from src.preprocessing import Example, build_examples

ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    """Fix every random generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model: torch.nn.Module, examples: list[Example], batch_size: int) -> tuple[np.ndarray, float]:
    """Return the logits, in the order of ``examples``, and the milliseconds per claim."""
    model.eval()
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].evidence))
    out, start = np.zeros((len(examples), 2), dtype=np.float32), time.perf_counter()
    for s in range(0, len(order), batch_size):
        index = order[s:s + batch_size]
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            out[index] = model([examples[i] for i in index]).float().cpu().numpy()
    return out, 1000 * (time.perf_counter() - start) / max(len(examples), 1)


def train(model: torch.nn.Module, examples: list[Example], dev: list[Example], cfg: dict, seed: int,
          checkpoint: Path) -> list[dict]:
    """Train with linear warm-up and decay; keep the epoch with the best dev accuracy."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(parameters, lr=float(cfg["lr"]), weight_decay=0.01)
    step_size = cfg["batch_size"] * cfg["grad_accum"]
    total = max(1, cfg["epochs"] * -(-len(examples) // step_size))
    warmup = max(1, total // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    rng, history, best, done = random.Random(seed), [], -1.0, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        order, losses = rng.sample(range(len(examples)), len(examples)), []
        for s in range(0, len(order), step_size):
            window = order[s:s + step_size]
            for b in range(0, len(window), cfg["batch_size"]):
                batch = [examples[i] for i in window[b:b + cfg["batch_size"]]]
                with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                    logits = model(batch)
                target = torch.tensor([e.label for e in batch], device=logits.device)
                loss = torch.nn.functional.cross_entropy(logits.float(), target)
                scaler.scale(loss * len(batch) / len(window)).backward()
                losses.append(loss.item())
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimiser)
            scaler.update()
            optimiser.zero_grad(set_to_none=True)
            schedule.step()
            done += 1
            if done % 25 == 0:
                print(f"step {done}/{total} loss {np.mean(losses[-100:]):.3f}", flush=True)
        logits, _ = predict(model, dev, 2 * cfg["batch_size"])
        accuracy = float((logits.argmax(1) == [e.label for e in dev]).mean())
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "dev_accuracy": accuracy})
        print(history[-1], flush=True)
        if accuracy > best:
            best = accuracy
            torch.save({k: v.detach().cpu().clone() for k, v in model.trainable_state().items()}, checkpoint)
    model.model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=False)
    return history


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--model", required=True, choices=["modernbert", "qwen"])
    parser.add_argument("--evidence", default="retrieved", choices=["none", "gold", "retrieved"],
                        help="evidence seen in training")
    parser.add_argument("--zero-shot", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--limit", type=int, help="use a few examples only (smoke test)")
    parser.add_argument("--dev-only", action="store_true", help="tuning runs: never touch the test set")
    parser.add_argument("--external", action="store_true", help="also evaluate on FinDVer")
    parser.add_argument("--tag", default="")
    parser.add_argument("--output", default=str(ROOT / "results"))
    args = parser.parse_args()
    settings = yaml.safe_load(Path(args.config).read_text())
    cfg, data = dict(settings[args.model]), settings["data"]
    cfg.update({k: v for k, v in (("lr", args.lr), ("epochs", args.epochs), ("lora_rank", args.lora_rank)) if v is not None})
    seed = settings["seed"] if args.seed is None else args.seed
    set_seed(seed)
    run = "_".join(x for x in (args.model, "zeroshot" if args.zero_shot else args.evidence, args.tag, f"s{seed}") if x)
    out = Path(args.output) / run
    out.mkdir(parents=True, exist_ok=True)
    model = build_verifier(cfg, args.zero_shot)
    if torch.cuda.is_available() and not cfg.get("load_in_4bit"):
        model.cuda()
    history: list[dict] = []
    start = time.perf_counter()
    if not args.zero_shot:
        examples = build_examples("train", args.evidence, data["top_k"], data["train_gold"], seed, args.limit)
        dev = build_examples("dev", args.evidence, data["top_k"], limit=args.limit)
        history = train(model, examples, dev, cfg, seed, out / "best.pt")
    report = {"run": run, "config": cfg, "seed": seed, "train_evidence": args.evidence, "history": history,
              "train_seconds": round(time.perf_counter() - start), "scores": {},
              "parameters": sum(p.numel() for p in model.parameters())}
    plan = [(split, mode) for split in (("dev",) if args.dev_only else ("dev", "test"))
            for mode in (("none",) if args.evidence == "none" and not args.zero_shot else ("none", "gold", "retrieved"))]
    if args.external and not args.dev_only:
        plan += [("findver", "gold"), ("findver", "retrieved")]
    for split, mode in plan:
        examples, batch_size = build_examples(split, mode, data["top_k"], limit=args.limit), 2 * cfg["batch_size"]
        if split == "findver":  # filings with longer passages
            model.max_length, batch_size = data["external_max_length"], max(1, cfg["batch_size"] // 2)
        logits, ms = predict(model, examples, batch_size)
        labels = np.array([e.label for e in examples])
        np.savez(out / f"{split}_{mode}.npz", ids=[e.id for e in examples], logits=logits, labels=labels)
        report["scores"][f"{split}_{mode}"] = {"accuracy": round(float((logits.argmax(1) == labels).mean()), 4),
                                               "ms_per_claim": round(ms, 1)}
        print(split, mode, report["scores"][f"{split}_{mode}"], flush=True)
    if torch.cuda.is_available():
        report["gpu"] = torch.cuda.get_device_name(0)
        report["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    main()
