"""Build the claim-verification dataset (claims + evidence corpus) from FinQA.

Usage: python -m data.scripts.build_claims
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.claims import (clean_text, flip, formula_errors, is_clearly_false, is_consistent,
                        is_directional, match_roundness, number_errors, points_down, read_style, render, set_direction,
                        table_errors, to_template)
from src.programs import execute, parse_program

SEED = 13
DATA = Path(__file__).resolve().parents[1]
SHARES = {"train": 0.75, "dev": 0.10, "test": 0.15}
NAMES: dict[str, str] = json.loads((DATA / "scripts" / "companies.json").read_text())


def company(row: dict) -> str:
    """Company name of a FinQA example."""
    return NAMES[row["filename"].split("/")[0]]


def split_companies(rows: list[dict]) -> dict[str, str]:
    """Assign every company to one split, so that no company is shared."""
    counts = Counter(company(r) for r in rows)
    names = sorted(counts)
    random.Random(SEED).shuffle(names)
    names.sort(key=lambda n: -counts[n] // 100)
    filled, out = Counter(), {}
    for name in names:
        split = min(SHARES, key=lambda s: (filled[s] + counts[name]) / SHARES[s])
        out[name] = split
        filled[split] += counts[name]
    return out


def page_passages(row: dict) -> list[dict]:
    """Cut one report page into passages: one per sentence and one per table row."""
    page, year = row["filename"], row["filename"].split("/")[1]
    title = f"{company(row)} {year}"
    out = []
    for i, sentence in enumerate(row["pre_text"] + row["post_text"]):
        text = clean_text(sentence)
        if len(re.findall(r"\w+", text)) >= 4:
            out.append({"id": f"{page}#text_{i}", "title": title, "text": text})
    header = row["table"][0]
    for i, cells in enumerate(row["table"]):
        body = "; ".join(f"{h or 'item'}: {c}" for h, c in zip(header[1:], cells[1:]))
        text = clean_text(" | ".join(cells) if i == 0 else f"{cells[0]} | {body}")
        out.append({"id": f"{page}#table_{i}", "title": title, "text": text})
    return out


def repair_dashes(row: dict) -> None:
    """Restore the em dashes that FinQA turned into '2014' (its Unicode code) in empty table cells."""
    row["table"] = [row["table"][0]] + [
        [cells[0]] + ["-" if re.fullmatch(r"[$ ]*2014[ %]*", c) else c for c in cells[1:]] for cells in row["table"][1:]]


def base_claim(row: dict, skipped: Counter) -> dict | None:
    """True claim plus every candidate false value, or None with the reason counted."""
    qa = row["qa"]
    template = to_template(qa["question"])
    if template is None:
        skipped["question form not supported"] += 1
        return None
    try:
        steps = parse_program(qa["program"])
        value = execute(steps)
    except (ValueError, ZeroDivisionError, IndexError):
        skipped["program not arithmetic"] += 1
        return None
    styled = read_style(qa["answer"], value)
    if styled is None:
        skipped["answer disagrees with its program"] += 1
        return None
    shown, style = styled
    directed = set_direction(template, shown)
    if directed is None:
        skipped["ambiguous sign"] += 1
        return None
    rows = {int(k[6:]) for k in qa["gold_inds"] if k.startswith("table_")}
    rows = {r for r in rows if 0 < r < len(row["table"])}
    if not is_consistent(template, steps, shown, row["table"], rows):
        skipped["annotation mistake detected"] += 1
        return None
    text, shown = directed
    pools = table_errors(steps, row["table"], rows)
    pools["wrong_formula"] = formula_errors(steps)
    factor = 100 if style.percent else 1
    sign = 1 if shown * value > 0 else -1
    pools = {k: [v * factor * sign for v in vals] for k, vals in pools.items()}
    pools["wrong_number"] = number_errors(shown, random.Random(f"{SEED}-{row['id']}"))
    pools = {k: [match_roundness(v, shown, style) for v in vals] for k, vals in pools.items()}
    pools = {k: [v for v in vals if is_clearly_false(v, shown, style, text)] for k, vals in pools.items()}
    prefix = f"In {company(row)}'s {row['filename'].split('/')[1]} annual report, "
    return {"row": row, "template": text, "value": shown, "style": style, "prefix": prefix,
            "pools": {k: v for k, v in pools.items() if v}, "n_facts": len(qa["gold_inds"]),
            "n_steps": len(steps)}


def choose_errors(items: list[dict], rng: random.Random) -> None:
    """Give each item one error type, keeping types and directions balanced."""
    movable = [x for x in items if is_directional(x["template"], x["value"], x["style"])]
    up = [x for x in movable if not points_down(x["template"], x["value"])]
    down = [x for x in movable if points_down(x["template"], x["value"])]
    k = min(len(up), len(down), len(items) // 10)
    flipped = {id(x) for x in rng.sample(up, k) + rng.sample(down, k)}
    used: Counter = Counter()
    for item in rng.sample(items, len(items)):
        if id(item) in flipped:
            item["error"] = "wrong_direction"
            item["false"] = flip(item["template"], item["value"])
            continue
        kind = min(sorted(item["pools"]), key=lambda t: used[t])
        used[kind] += 1
        item["error"] = kind
        item["false"] = (item["template"], rng.choice(item["pools"][kind]))


def sentence(item: dict, template: str, value: float) -> str:
    """Write the final claim."""
    return item["prefix"] + template.replace("{x}", render(value, item["style"])) + "."


def main() -> None:
    """Create claims_{train,dev,test}.jsonl, corpus.jsonl and stats.json."""
    rows = [r for s in ("train", "dev", "test") for r in json.loads((DATA / "raw" / f"finqa_{s}.json").read_text())]
    assignment, skipped = split_companies(rows), Counter()
    items: dict[str, list[dict]] = defaultdict(list)
    corpus, seen = {}, set()
    for row in rows:
        repair_dashes(row)
        if row["filename"] not in seen:
            seen.add(row["filename"])
            corpus.update({p["id"]: p for p in page_passages(row)})
        item = base_claim(row, skipped)
        if item is None:
            continue
        if not item["pools"]:
            skipped["no credible false value"] += 1
            continue
        items[assignment[company(row)]].append(item)
    out_dir = DATA / "processed"
    out_dir.mkdir(exist_ok=True)
    stats: dict = {"finqa_questions": len(rows), "skipped": dict(skipped), "splits": {}}
    known: set[str] = set()
    for split in SHARES:
        rng = random.Random(f"{SEED}-{split}")
        choose_errors(items[split], rng)
        claims = []
        for item in items[split]:
            row = item["row"]
            true, false = (sentence(item, item["template"], item["value"]), sentence(item, *item["false"]))
            evidence = [f"{row['filename']}#{k}" for k in row["qa"]["gold_inds"] if f"{row['filename']}#{k}" in corpus]
            if true in known or false in known or not evidence:
                continue
            known.update((true, false))
            common = {"pair_id": row["id"], "company": company(row), "year": int(row["filename"].split("/")[1]),
                      "page": row["filename"], "evidence": evidence, "n_steps": item["n_steps"],
                      "program": row["qa"]["program"]}
            claims.append({"id": row["id"] + "-T", "claim": true, "label": "SUPPORTED", "error": None, **common})
            claims.append({"id": row["id"] + "-F", "claim": false, "label": "REFUTED", "error": item["error"], **common})
        rng.shuffle(claims)
        with open(out_dir / f"claims_{split}.jsonl", "w") as f:
            f.writelines(json.dumps(c) + "\n" for c in claims)
        stats["splits"][split] = {
            "claims": len(claims), "companies": len({c["company"] for c in claims}),
            "pages": len({c["page"] for c in claims}),
            "errors": dict(Counter(c["error"] for c in claims if c["error"])),
            "multi_evidence_share": round(sum(len(c["evidence"]) > 1 for c in claims) / len(claims), 3)}
    with open(out_dir / "corpus.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in corpus.values())
    stats["corpus"] = {"passages": len(corpus), "pages": len(seen)}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
