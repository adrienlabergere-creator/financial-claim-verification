"""Teach the LLM to write the calculation behind a claim, then decide with the calculator.

The target is the true calculation for true and false claims alike: the model never sees the
label, and the comparison is done by code.

Usage: python -m src.train_calculator --seed 0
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

from models.advanced import LLMVerifier
from src.calculator import canonical_program, check
from src.preprocessing import Example, build_examples, load_jsonl
from src.training import ROOT, set_seed

INSTRUCTION = ("You check claims about company annual reports. Use only the passages. Write the calculation that gives "
               "the true value of the quantity in the claim, with add, subtract, multiply and divide; #0 is the result "
               "of the first step. Write a change as new minus old. Do not trust the number in the claim.")


def targets(split: str) -> dict[str, str]:
    """Claim id -> correct calculation, for the claims whose calculation decides them correctly."""
    claims = load_jsonl(f"claims_{split}")
    true = {c["pair_id"]: c["claim"] for c in claims if c["label"] == "SUPPORTED"}
    out = {}
    for c in claims:
        program = canonical_program(true[c["pair_id"]], c["program"])
        if check(c["claim"], program).supported == (c["label"] == "SUPPORTED"):
            out[c["id"]] = program
    return out


def trained_weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Copy of the LoRA adapters on the CPU."""
    return {k: v.detach().cpu().clone() for k, v in model.trainable_state().items()}


def one_per_pair(examples: list[Example], seed: int) -> list[Example]:
    """Keep the true or the false version of each claim: both have the same target calculation."""
    kept: dict[str, Example] = {}
    for example in random.Random(seed).sample(examples, len(examples)):
        kept.setdefault(example.id[:-2], example)
    return [e for e in examples if kept[e.id[:-2]] is e]


class ProgramWriter(LLMVerifier):
    """LLM with LoRA adapters that generates programs."""

    def prompt(self, example: Example) -> str:
        """Chat prompt; passages are cut if needed so that the claim always remains."""
        tokens = self.tokenizer.encode(example.evidence, add_special_tokens=False)[:self.max_length - 300]
        content = f"{INSTRUCTION}\n\nPassages:\n{self.tokenizer.decode(tokens)}\n\nClaim: {example.claim}\n\nCalculation:"
        return self.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    def loss(self, examples: list[Example], programs: list[str]) -> torch.Tensor:
        """Cross-entropy on the tokens of the calculation only."""
        rows = []
        for example, program in zip(examples, programs):
            question = self.tokenizer.encode(self.prompt(example), add_special_tokens=False)
            answer = self.tokenizer.encode(program, add_special_tokens=False) + [self.tokenizer.eos_token_id]
            rows.append((question, answer))
        width, pad = max(len(q) + len(a) for q, a in rows), self.tokenizer.pad_token_id
        ids = torch.tensor([[pad] * (width - len(q) - len(a)) + q + a for q, a in rows])
        labels = torch.tensor([[-100] * (width - len(a)) + a for _, a in rows])
        mask = torch.tensor([[0] * (width - len(q) - len(a)) + [1] * (len(q) + len(a)) for q, a in rows])
        keep = max(len(a) for _, a in rows) + 1
        device = self.model.device
        logits = self.model(input_ids=ids.to(device), attention_mask=mask.to(device), logits_to_keep=keep).logits
        return torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                                 labels[:, -(keep - 1):].reshape(-1).to(device), ignore_index=-100)

    @torch.no_grad()
    def write(self, examples: list[Example], batch_size: int) -> tuple[list[str], np.ndarray, float]:
        """Greedy calculations, the probability of each, and milliseconds per claim."""
        self.model.eval()
        order = sorted(range(len(examples)), key=lambda i: len(examples[i].evidence))
        programs, probability, start = [""] * len(examples), np.zeros(len(examples)), time.perf_counter()
        for s in range(0, len(order), batch_size):
            index = order[s:s + batch_size]
            batch = self.tokenizer([self.prompt(examples[i]) for i in index], padding=True, add_special_tokens=False,
                                   return_tensors="pt").to(self.model.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                out = self.model.generate(**batch, max_new_tokens=80, do_sample=False, use_cache=True,
                                          return_dict_in_generate=True, output_logits=True,
                                          pad_token_id=self.tokenizer.pad_token_id)
            new = out.sequences[:, batch["input_ids"].shape[1]:]
            alive, total = torch.ones(len(index), device=new.device), torch.zeros(len(index), device=new.device)
            for t, logits in enumerate(out.logits):
                chosen = torch.log_softmax(logits.float(), -1).gather(1, new[:, t:t + 1])[:, 0]
                total += chosen * alive
                alive = alive * (new[:, t] != self.tokenizer.eos_token_id)
            for i, text, p in zip(index, self.tokenizer.batch_decode(new, skip_special_tokens=True), total.exp().tolist()):
                programs[i], probability[i] = text.strip(), p
        return programs, probability, 1000 * (time.perf_counter() - start) / max(len(examples), 1)

    @torch.no_grad()
    def write_many(self, examples: list[Example], batch_size: int, beams: int = 5,
                   max_tokens: int = 96) -> list[list[tuple[str, float]]]:
        """Beam search: the most likely calculations of each claim, with their probabilities.

        The passages are read once and the cache is then shared by the beams, which costs little more
        than writing a single calculation.
        """
        self.model.eval()
        eos, device = self.tokenizer.eos_token_id, self.model.device
        order = sorted(range(len(examples)), key=lambda i: len(examples[i].evidence))
        found: list[list[tuple[str, float]]] = [[] for _ in examples]
        for s in range(0, len(order), batch_size):
            index = order[s:s + batch_size]
            batch = self.tokenizer([self.prompt(examples[i]) for i in index], padding=True, add_special_tokens=False,
                                   return_tensors="pt").to(device)
            n, mask = len(index), batch["attention_mask"]
            with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                places = (mask.cumsum(1) - 1).clamp(min=0)  # padding is on the left
                out = self.model(**batch, position_ids=places, use_cache=True, logits_to_keep=1)
                total, token = torch.log_softmax(out.logits[:, -1].float(), -1).topk(beams)
                cache, position = out.past_key_values, mask.sum(1, keepdim=True).repeat_interleave(beams, 0)
                cache.batch_repeat_interleave(beams)
                mask, text = mask.repeat_interleave(beams, 0), token.view(-1, 1)
                for _ in range(max_tokens - 1):
                    done = text[:, -1] == eos
                    if (done | (total.view(-1) < np.log(1e-3))).all():  # what is left is too unlikely to matter
                        break
                    mask = torch.cat([mask, mask.new_ones(n * beams, 1)], 1)
                    logits = self.model(input_ids=text[:, -1:], attention_mask=mask, position_ids=position,
                                        past_key_values=cache, use_cache=True).logits[:, -1].float()
                    step = torch.log_softmax(logits, -1)
                    step[done] = float("-inf")
                    step[done, eos] = 0.0
                    total, best = (total.view(-1, 1) + step).view(n, -1).topk(beams)
                    parent = (best // step.shape[1] + beams * torch.arange(n, device=device)[:, None]).view(-1)
                    text = torch.cat([text[parent], (best % step.shape[1]).view(-1, 1)], 1)
                    mask, position = mask[parent], position + 1
                    cache.reorder_cache(parent)
            written = self.tokenizer.batch_decode(text, skip_special_tokens=True)
            for k, i in enumerate(index):
                found[i] = [(written[k * beams + b].strip(), float(total[k, b].exp())) for b in range(beams)]
        return found


def evaluate(model: ProgramWriter, split: str, mode: str, top_k: int, batch_size: int, limit: int | None) -> dict:
    """Write, execute and compare; a claim without a valid calculation counts as refuted."""
    examples = build_examples(split, mode, top_k, limit=limit)
    programs, probability, ms = model.write(examples, batch_size)
    rows = []
    for e, program, p in zip(examples, programs, probability):
        result = check(e.claim, program)
        rows.append({"id": e.id, "label": e.label, "prediction": int(bool(result.supported)), "program": program,
                     "computed": result.computed, "claimed": result.claimed, "valid": result.supported is not None,
                     "probability": round(float(p), 4)})
    accuracy = float(np.mean([r["prediction"] == r["label"] for r in rows]))
    return {"rows": rows, "scores": {"accuracy": round(accuracy, 4), "ms_per_claim": round(ms, 1),
                                     "valid": round(float(np.mean([r["valid"] for r in rows])), 4)}}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--zero-shot", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", default=str(ROOT / "results"))
    args = parser.parse_args()
    settings = yaml.safe_load(Path(args.config).read_text())
    cfg, data = dict(settings["qwen"]), settings["data"]
    epochs, size = args.epochs or cfg["epochs"], cfg["batch_size"]
    set_seed(args.seed)
    run = f"calculator_{'zeroshot' if args.zero_shot else 'retrieved'}_s{args.seed}"
    out = Path(args.output) / run
    out.mkdir(parents=True, exist_ok=True)
    model = ProgramWriter(cfg["name"], cfg["max_length"], 0 if args.zero_shot else cfg["lora_rank"], cfg["load_in_4bit"])
    if torch.cuda.is_available() and not cfg["load_in_4bit"]:
        model.cuda()
    start = time.perf_counter()
    if not args.zero_shot:
        gold = targets("train")
        examples = [e for e in build_examples("train", "retrieved", data["top_k"], True, args.seed, args.limit) if e.id in gold]
        examples = one_per_pair(examples, args.seed)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimiser = torch.optim.AdamW(parameters, lr=float(cfg["lr"]), weight_decay=0.01)
        window = size * cfg["grad_accum"]
        total = epochs * -(-len(examples) // window)
        warmup = max(1, total // 20)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimiser, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
        scaler, rng, losses = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available()), random.Random(args.seed), []
        checkpoint, resumed = out / "resume.pt", 0
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu")
            model.model.load_state_dict(state["weights"], strict=False)
            for part, name in ((optimiser, "optimiser"), (schedule, "schedule"), (scaler, "scaler")):
                part.load_state_dict(state[name])
            resumed = state["step"]
            print(f"step {resumed}/{total} resumed", flush=True)
        for epoch in range(epochs):
            model.train()
            order = rng.sample(examples, len(examples))
            for s in range(0, len(order), window):
                done = epoch * -(-len(order) // window) + s // window + 1
                if done <= resumed:
                    continue
                group = order[s:s + window]
                for b in range(0, len(group), size):
                    batch = group[b:b + size]
                    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                        loss = model.loss(batch, [gold[e.id] for e in batch])
                    scaler.scale(loss * len(batch) / len(group)).backward()
                    losses.append(loss.item())
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                scaler.step(optimiser)
                scaler.update()
                optimiser.zero_grad(set_to_none=True)
                schedule.step()
                if done % 40 == 0 or done == total:
                    torch.save({"step": done, "weights": trained_weights(model), "optimiser": optimiser.state_dict(),
                                "schedule": schedule.state_dict(), "scaler": scaler.state_dict()}, out / "resume.tmp")
                    (out / "resume.tmp").replace(checkpoint)
                if done % 20 == 0 or done == total:
                    print(f"step {done}/{total} loss {np.mean(losses[-80:]):.3f}", flush=True)
        torch.save(trained_weights(model), out / "best.pt")
    report = {"run": run, "config": cfg, "seed": args.seed, "epochs": epochs, "scores": {},
              "train_seconds": round(time.perf_counter() - start)}
    for split, mode in (("dev", "retrieved"), ("dev", "gold"), ("test", "retrieved"), ("test", "gold")):
        path = out / f"{split}_{mode}.json"
        result = json.loads(path.read_text()) if path.exists() else evaluate(model, split, mode, data["top_k"], 4 * size, args.limit)
        path.write_text(json.dumps(result))
        report["scores"][f"{split}_{mode}"] = result["scores"]
        print(split, mode, result["scores"], flush=True)
    if torch.cuda.is_available():
        report["gpu"], report["peak_memory_gb"] = torch.cuda.get_device_name(0), round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
