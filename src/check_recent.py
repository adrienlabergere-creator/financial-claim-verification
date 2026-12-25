"""Small check outside the dataset: hand-written claims on three annual results published in 2025.

Each calculation gives one true claim and one false claim. Usage: python -m src.check_recent
"""

from __future__ import annotations

import json
from pathlib import Path

from src.inference import ClaimVerifier, Settings
from src.own_report import read_pages

ROOT = Path(__file__).resolve().parents[1]
GROWTH = lambda new, old: 100 * (new - old) / old  # noqa: E731
# report, sentence, true value, false value (another line, another year or a wrong base)
CLAIMS = [
    ("apple", "Apple's operating income grew by {:.1f}% between 2024 and 2025.", GROWTH(133050, 123216), GROWTH(416161, 391035)),
    ("apple", "In 2025, Services brought in {:.1f}% of Apple's total net sales.", 100 * 109158 / 416161, 100 * 96169 / 391035),
    ("apple", "Apple's research and development spending rose by {:.1f}% from 2024 to 2025.", GROWTH(34550, 31370), GROWTH(27601, 26097)),
    ("apple", "Apple's gross margin was {:.1f}% of total net sales in 2025.", 100 * 195201 / 416161, 100 * 180683 / 391035),
    ("apple", "Apple's net income increased by {:.1f}% in 2025 compared with 2024.", GROWTH(112010, 93736), GROWTH(132729, 123485)),
    ("apple", "Apple paid {:.0f} million dollars less in income taxes in 2025 than in 2024.", 29749 - 20719, 29749 - 26097),
    ("apple", "Net sales of products at Apple went up by {:.1f}% between 2024 and 2025.", GROWTH(307003, 294866), GROWTH(416161, 391035)),
    ("apple", "Apple's net income was {:.1f}% of its total net sales in 2025.", 100 * 112010 / 416161, 100 * 133050 / 416161),
    ("walmart", "Walmart's operating income grew by {:.1f}% between 2024 and 2025.", GROWTH(29348, 27012), GROWTH(27012, 20428)),
    ("walmart", "Walmart's net sales increased by {:.1f}% from 2023 to 2025.", GROWTH(674538, 605881), GROWTH(674538, 642637)),
    ("walmart", "Walmart's consolidated net income rose by {:.1f}% from 2023 to 2024.", GROWTH(16270, 11292), GROWTH(20157, 16270)),
    ("walmart", "Walmart had {:.0f} more units at the end of 2025 than at the end of 2024.", 10771 - 10616, 10771 - 10623),
    ("walmart", "Walmart's average operating income over 2023, 2024 and 2025 was {:.0f} million dollars.",
     (29348 + 27012 + 20428) / 3, (29348 + 27012) / 2),
    ("walmart", "Walmart's operating expenses increased by {:.0f} million dollars between 2024 and 2025.", 139884 - 130971, 130971 - 127140),
    ("microsoft", "Microsoft's foreign income before income taxes grew by {:.1f}% between 2024 and 2025.", GROWTH(54415, 44901), GROWTH(69212, 62886)),
    ("microsoft", "Microsoft's U.S. income before income taxes rose by {:.1f}% from 2023 to 2024.", GROWTH(62886, 52917), GROWTH(69212, 62886)),
    ("microsoft", "Microsoft's total income before income taxes was {:.0f} million dollars in 2025.", 69212 + 54415, 62886 + 44901),
    ("microsoft", "Foreign income made up {:.1f}% of Microsoft's income before income taxes in 2025.",
     100 * 54415 / (69212 + 54415), 100 * 44901 / (62886 + 44901)),
]


def main() -> None:
    """Check every claim and save the answers."""
    verifier = ClaimVerifier(Settings(**json.loads((ROOT / "configs" / "inference.json").read_text())))
    reports = {}
    for name in ("apple", "walmart", "microsoft"):
        path = ROOT / "data" / "recent" / f"{name}_2025.txt"
        reports[name] = verifier.read(read_pages(path.read_bytes(), path.name), f"{name.title()} 2025")
    rows = []
    for name, sentence, true, false in CLAIMS:
        assert sentence.format(true) != sentence.format(false), sentence
        for value, truth in ((true, "SUPPORTED"), (false, "REFUTED")):
            v = verifier.check(sentence.format(value), reports[name])
            valid = sum(c["probability"] for c in v.candidates if c["confirms"] is not None)
            confirming = sum(c["probability"] for c in v.candidates if c["confirms"])
            forced = "SUPPORTED" if valid and confirming / valid >= verifier.settings.share else "REFUTED"  # without abstaining
            rows.append({"claim": v.claim, "truth": truth, "answer": forced, "shown": v.label, "confidence": round(v.confidence, 3),
                         "calculation": v.steps})
            print("ok " if forced == truth else "BAD", v.label, v.claim, v.steps, flush=True)
    result = {"n": len(rows), "accuracy": sum(r["answer"] == r["truth"] for r in rows) / len(rows), "claims": rows}
    (ROOT / "results" / "recent_reports.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"{result['accuracy']:.1%} of {result['n']} claims")


if __name__ == "__main__":
    main()
