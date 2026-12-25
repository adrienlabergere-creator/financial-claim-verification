"""Look of the demo, shared by app.py and online/app.py.

The page borrows from an accounting office: evidence on green-bar paper, the calculation on the tape
of an adding machine, numbers circled in red pencil and a rubber stamp for the verdict.
"""

from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING

import streamlit as st

from src.programs import execute, parse_program
from src.retrieval import tokenize

if TYPE_CHECKING:
    from src.inference import Verdict

STAMPS = {"SUPPORTED": ("Adds up", "ok"), "REFUTED": ("Doesn't add up", "no"), "UNSURE": ("Can't say", "maybe")}
SENTENCES = {"SUPPORTED": "The calculation gives the claimed number.",
             "REFUTED": "The calculation gives another number.",
             "UNSURE": "The model is not sure enough. Better ask a person."}
SYMBOLS = {"add": "+", "subtract": "−", "multiply": "×", "divide": "÷"}
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;800&family=Barlow:wght@400;600&family=Courier+Prime:wght@400;700&display=swap');
.stApp{font-family:'Barlow',sans-serif}
.stApp p,.stApp label,.stApp button,.stApp li,.stApp textarea{font-family:'Barlow',sans-serif}
.block-container{max-width:860px;padding-top:3rem}
.big{font:800 4.4rem/.92 'Barlow Condensed',sans-serif;letter-spacing:-.01em;color:#14231b;margin:0 0 .5rem}
.lead{font-size:1.12rem;color:#2c4336;max-width:36rem;margin:0 0 1.2rem}
.claim{background:#fff;padding:1.3rem 1.5rem;font-size:1.3rem;line-height:1.42;color:#14231b;box-shadow:0 1px 0 #9dbba4,0 9px 18px -12px #14231b66}
.claim u{text-decoration:none;box-shadow:inset 0 -.55em 0 #ffe45c}
.bench{display:flex;gap:2.2rem;align-items:flex-start;margin:1.6rem 0 1.2rem;flex-wrap:wrap}
.tape{font:400 1.12rem/1.6 'Courier Prime',monospace;background:#fff;color:#14231b;width:17.5rem;padding:1.1rem 1.2rem 1.9rem;
 box-shadow:0 10px 18px -12px #14231b88;clip-path:polygon(0 0,100% 0,100% calc(100% - 9px),95% 100%,90% calc(100% - 9px),85% 100%,80% calc(100% - 9px),75% 100%,70% calc(100% - 9px),65% 100%,60% calc(100% - 9px),55% 100%,50% calc(100% - 9px),45% 100%,40% calc(100% - 9px),35% 100%,30% calc(100% - 9px),25% 100%,20% calc(100% - 9px),15% 100%,10% calc(100% - 9px),5% 100%,0 calc(100% - 9px))}
.tape div{display:flex;justify-content:space-between}.tape .sum{border-top:1px solid #14231b;font-weight:700}
.tape .last{margin-top:.6rem;border-top:3px double #14231b;padding-top:.35rem;font-weight:700}
.stamp{display:inline-block;font:800 3.1rem/1 'Barlow Condensed',sans-serif;text-transform:uppercase;padding:.32rem .8rem .42rem;border:.32rem solid;border-radius:.5rem;transform:rotate(-5deg);margin:.7rem 0 1.5rem;mix-blend-mode:multiply}
.ok{color:#13713f}.no{color:#cf2f27}.maybe{color:#2746b8}
.verdict p{margin:.15rem 0;font-size:1.05rem;color:#14231b;max-width:20rem}
.paper{background:#fff;padding:0 2.3rem;position:relative;font:400 .98rem/1.55 'Courier Prime',monospace;color:#14231b;box-shadow:0 10px 18px -12px #14231b88}
.paper:before,.paper:after{content:'';position:absolute;top:0;bottom:0;width:1.5rem;background:radial-gradient(circle,#cfe3d2 32%,transparent 36%) center/1.5rem 1.5rem}
.paper:before{left:0;border-right:1px dashed #a9c6af}.paper:after{right:0;border-left:1px dashed #a9c6af}
.paper .row{padding:.55rem .9rem}.paper .row:nth-child(odd){background:#e4f2e4}
.paper .src{font:600 .8rem/1.3 'Barlow',sans-serif;color:#4c6b57}
.paper mark{background:#fff3a6;color:inherit;padding:0}
.pen{border:2px solid #cf2f27;border-radius:52% 46% 55% 44%/60% 48% 56% 50%;padding:0 .32em .02em;margin:0 .05em;font-weight:700}
h3.part{font:800 1.75rem/1.1 'Barlow Condensed',sans-serif;color:#14231b;margin:1.7rem 0 .7rem;padding:0}
@media(max-width:640px){.big{font-size:3.1rem}.paper{padding:0 1.7rem}.tape{width:100%}}
"""


def setup(lead: str) -> None:
    """Page settings, styles and title."""
    st.set_page_config(page_title="Does it add up?", page_icon="🧮")
    st.html(f"<style>{CSS}</style>")
    st.html(f"<div class='big'>Does it add up?</div><p class='lead'>{lead}</p>")


def part(title: str) -> None:
    """Title of a part of the page."""
    st.html(f"<h3 class='part'>{html.escape(title)}</h3>")


def show_claim(text: str, claimed: str) -> None:
    """The claim on a sheet of paper, with its number under the highlighter."""
    safe, number = html.escape(text), html.escape(claimed)
    head, found, tail = safe.rpartition(number)
    st.html(f"<div class='claim'>{head}{f'<u>{number}</u>' if found else ''}{tail}</div>")


def highlight(text: str, claim: str, program: str) -> str:
    """Highlight the words shared with the claim, and circle the numbers used in the calculation."""
    shared, used = set(tokenize(claim)), set(tokenize(program))
    out = []
    for piece in re.split(r"(\d[\d,]*(?:\.\d+)?|[A-Za-z&*]+)", text):
        token = tokenize(piece)
        safe = html.escape(piece)
        if token and token[0] in used and re.match(r"\d", token[0]):
            safe = f"<span class='pen'>{safe}</span>"
        elif token and token[0] in shared:
            safe = f"<mark>{safe}</mark>"
        out.append(safe)
    return "".join(out).replace("$", "&#36;")


def number(value: float) -> str:
    """Short form of a number."""
    return f"{value:,.0f}" if abs(value) >= 1e5 else f"{value:,.6g}"


def tape(program: str, claimed: str, computed: float | None) -> str:
    """The calculation as printed by an adding machine."""
    try:
        steps = parse_program(program)
        values = [execute(steps[:i + 1]) for i in range(len(steps))]
    except (ValueError, ZeroDivisionError, IndexError, OverflowError):
        return "<div class='tape'><div>no valid calculation</div></div>"

    def term(argument: str) -> str:
        if argument.startswith("#"):
            return number(values[int(argument[1:])])
        text = argument.replace("const_m", "-").replace("const_", "")
        whole, dot, rest = text.replace(",", "").partition(".")
        return html.escape(f"{int(whole):,}{dot}{rest}" if whole.lstrip("-").isdigit() else text)

    lines = []
    for i, ((op, a, b), value) in enumerate(zip(steps, values)):
        if a != f"#{i - 1}":
            lines.append(f"<div><span></span><span>{term(a)}</span></div>")
        lines.append(f"<div><span>{SYMBOLS[op]}</span><span>{term(b)}</span></div>")
        lines.append(f"<div class='sum'><span>=</span><span>{number(value)}</span></div>")
    unit = "%" if claimed.endswith("%") else ""
    result = "" if computed is None else f"{computed:,.{0 if float(computed).is_integer() else 2}f}{unit}"
    lines.append(f"<div class='last'><span>result</span><span>{result}</span></div>")
    lines.append(f"<div><span>claim</span><span>{html.escape(claimed)}</span></div>")
    return f"<div class='tape'>{''.join(lines)}</div>"


def show(verdict: Verdict) -> None:
    """Display the calculation, the verdict and the evidence."""
    word, style = STAMPS[verdict.label]
    seconds = (verdict.retrieval_ms + verdict.verification_ms) / 1000
    timing = f"<p>Answered in {seconds:.1f} seconds.</p>" if seconds else ""
    st.html(f"<div class='bench'>{tape(verdict.program, verdict.claimed, verdict.computed)}<div class='verdict'>"
            f"<div class='stamp {style}'>{word}</div><p>{SENTENCES[verdict.label]}</p>"
            f"<p><b>{verdict.confidence:.0%}</b> chance that this verdict is right.</p>{timing}</div></div>")
    with st.expander("The five calculations it hesitated between"):
        rows = "".join(
            f"<div class='row'>{html.escape('; '.join(c['steps'])) or 'cannot be executed'}"
            f"<div class='src'>probability {c['probability']:.1%}{', confirms the claim' if c['confirms'] else ''}</div></div>"
            for c in verdict.candidates)
        st.html(f"<div class='paper'>{rows}</div>")
    part("What it read in the annual reports")
    st.html(paper(verdict.passages, verdict.claim, verdict.program))


def paper(passages: list[dict], claim: str, program: str = "") -> str:
    """Passages on green-bar paper, with those used in the calculation first."""
    lines = [(highlight(p["text"], claim, program), p) for p in passages]
    lines.sort(key=lambda line: "class='pen'" not in line[0])
    return "<div class='paper'>" + "".join(
        f"<div class='row'>{text}<div class='src'>{html.escape(p['title'])}, page {p['id'].split('page_')[1].split('.')[0]}</div></div>"
        for text, p in lines) + "</div>"
