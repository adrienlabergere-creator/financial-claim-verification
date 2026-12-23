"""Convert FinDVer (Zhao et al., EMNLP 2024, MIT licence) into an external test set.

FinDVer claims are written by experts about recent 10-K/10-Q filings: another source, another
period and another style than the training claims. Passages are retrieved with BM25 inside the
report named by the benchmark (its own setting), with the parameters tuned on the FinQA dev claims.

Usage: git clone --depth 1 https://github.com/yilunzhao/FinDVer data/raw/findver
       python -m data.scripts.build_findver
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src.retrieval import BM25, recall_at_k

DATA = Path(__file__).resolve().parents[1]
SOURCE = DATA / "raw" / "findver"
MAX_CHARS = 1500
TOP_K = 10


def chunks(text: str) -> list[str]:
    """Cut a long paragraph or table into pieces at line breaks."""
    out, current = [], ""
    for line in (x.strip() for x in text.split("\n") if x.strip()):
        line = re.sub(r"[\u200b\ufeff]", "", line)
        line = re.sub(r"\|(?:\s*\|)+", "|", re.sub(r"\s+", " ", line)).strip("| ")
        if not line:
            continue
        if current and len(current) + len(line) > MAX_CHARS:
            out.append(current)
            current = ""
        current = f"{current} {line}".strip()
    return out + [current] if current else out


def main() -> None:
    """Write claims_findver.jsonl, corpus_findver.jsonl and retrieved_findver.json."""
    rows = [r for s in ("testmini", "test") for r in json.loads((SOURCE / "data" / f"{s}.json").read_text())]
    corpus, claims, retrieved, recalls = [], [], {}, []
    by_report: dict[str, list[dict]] = {}
    for row in rows:
        by_report.setdefault(row["report"], []).append(row)
    for report, group in sorted(by_report.items()):
        ticker, date = report.split("-", 1)[0], report.split("-", 1)[1].rsplit("_", 1)[0]
        ids, texts = [], []
        for block in json.loads((SOURCE / "financial_reports" / report).read_text())["context"]:
            for j, piece in enumerate(chunks(block["context"])):
                ids.append(f"{report}#{block['id']}.{j}")
                texts.append(piece)
        title = f"{ticker} {date[:4]}"
        index = BM25(texts, 0.6, 1.0)
        kept: set[int] = set()
        for row in group:
            score = np.zeros(len(texts))
            for i, value in index.search(row["statement"], len(texts)):
                score[i] = value
            top = np.argsort(-score, kind="stable")[:TOP_K]
            blocks = {str(c) for c in row["relevant_context"]}
            gold = [i for i, p in enumerate(ids) if p.split("#")[1].split(".")[0] in blocks]
            gold = sorted(gold, key=lambda i: -score[i])[:TOP_K]
            if not gold:
                continue
            kept.update(gold, top.tolist())
            found = {ids[i].split("#")[1].split(".")[0] for i in top}
            recalls.append(recall_at_k(sorted(found), sorted(blocks), len(found)))
            retrieved[row["example_id"]] = [ids[i] for i in top]
            claims.append({"id": row["example_id"], "claim": row["statement"],
                           "label": "SUPPORTED" if row["entailment_label"] else "REFUTED", "error": None,
                           "subset": row["subset"], "split": row["split"], "company": ticker,
                           "page": report, "evidence": [ids[i] for i in gold]})
        corpus += [{"id": ids[i], "title": title, "text": texts[i]} for i in sorted(kept)]
    out = DATA / "processed"
    for name, items in (("claims_findver", claims), ("corpus_findver", corpus)):
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in items)
    (out / "retrieved_findver.json").write_text(json.dumps(retrieved))
    stats = {"claims": len(claims), "of": len(rows), "reports": len(by_report), "passages_kept": len(corpus),
             "recall@10": round(float(np.mean(recalls)), 3),
             "labels": dict(Counter(f"{c['subset']}-{c['label']}" for c in claims))}
    (out / "stats_findver.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
