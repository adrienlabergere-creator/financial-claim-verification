# Financial claim verification

## Overview

*"The operating income of Aon grew by 10.1% from 2010 to 2011."* Is it true? A reader can check it, but has to open an annual report of a hundred pages, find the right table, pick the right two numbers and redo the division. This project does these steps automatically. It takes a claim that contains a number, finds the evidence in company annual reports, redoes the calculation and answers **Supported**, **Refuted** or **Unsure**.

The project is *Option 2: Fact Verification with Evidence Retrieval*, applied to financial reports. Most fact-checking datasets ask whether a sentence agrees with a text. Here the claimed number is almost never printed in the report: only 3% of the claims show it on the page. The system therefore has to calculate, which is precisely what small language models do badly.

We built 11,004 true and false claims from [FinQA](https://github.com/czyssrs/FinQA), with a retrieval corpus of 77,990 passages. Every true claim has a false twin with the same wording, and no company appears in two splits. We then compared models that answer "true" or "false" directly with a small model that writes the **calculation** and leaves the arithmetic and the comparison to code.

**Main result.** On companies never seen in training, the model that answers directly is right 50% of the time, like a coin, even when it is given the right passages. The same model with a calculator reaches 78.0%. Reading its errors showed that one wrong calculation is enough to reject a true claim, so the final system proposes five calculations and accepts a claim when those that confirm it are likely enough. It reaches **85.0%**, and it shows its evidence and its calculation so that a person can check the answer.

![Test accuracy](results/figures/accuracy.png)

## Installation

**Prerequisites**: Python 3.11 or 3.12, 8 GB of memory and 10 GB of disk for the demo. Training needs a GPU: a free T4 is enough (`configs/config.yaml`), and a GPU with 24 GB such as the L4 is faster (`configs/fast_gpu.yaml`, 31 minutes for the main model).

```bash
git clone https://github.com/adrienlabergere-creator/financial-claim-verification
cd financial-claim-verification
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # requirements-demo.txt is enough for the demo
python -m data.scripts.download_finqa                 # downloads the reports
python -m data.scripts.build_claims                   # builds the claims and the passages
python -m pytest                                      # optional
```

## Dataset

**Source**: [FinQA](https://github.com/czyssrs/FinQA) (Chen et al., 2021, MIT licence): 8,281 questions about pages of S&P 500 annual reports, each with the sentences and table rows needed and the calculation of the answer.

| Split | Claims | Companies | Pages | Claims needing 2+ passages |
|---|---|---|---|---|
| Train | 8,320 | 72 | 1,857 | 53% |
| Dev | 1,072 | 29 | 239 | 44% |
| Test | 1,612 | 35 | 381 | 50% |

Half of the claims are true. The retrieval corpus has 77,990 passages (59,830 sentences and 18,160 table rows) from 2,789 pages.

**Preprocessing**

1. *Question to claim*: rules turn "what was the percentage change in revenue from 2010 to 2011?" and its answer into a sentence.
2. *False twin*: one thing changes, in five possible ways: another number, another row of the table, another period, the opposite direction, or a usual mistake in the formula (for instance dividing by the wrong year).
3. *Filters*: questions whose stored answer disagrees with their own calculation, ambiguous signs and detected annotation mistakes are removed.
4. *Splits by company*, so that a model cannot remember a company.
5. *Passages*: each sentence and each table row becomes one passage that starts with the company and the year.

**Checks**: a classifier that reads only the claim gets 52.5% on test, close to chance, so the wording does not give the answer away. Run `python -m data.scripts.check_claims` to reproduce them. The exploration is in [`notebooks/exploration.ipynb`](notebooks/exploration.ipynb).

**Download**: the claims are in `data/processed/`. The two scripts above rebuild them and the corpus.

## Model Architecture

```
claim ──► retrieval ──► 20 passages ──► Qwen3-1.7B + LoRA ──► 5 calculations ──► Python ──► verdict
          BM25 + dense                  writes programs       subtract(1314, 1194),       computes and
          + page support                                      divide(#0, 1194)            compares
```

- **Retrieval** (`src/retrieval.py`, `src/run_retrieval.py`): our own BM25, dense vectors from `bge-small-en-v1.5`, and a bonus for passages on pages where several passages match.
- **Calculator verifier** (`src/train_calculator.py`): Qwen3-1.7B with LoRA adapters writes the calculation that gives the *true* value. `src/calculator.py` executes it and compares the result with the claimed number, within rounding. The model never sees whether the claim is true during training.
- **Several calculations** (`src/candidates.py`): the final system reads 20 passages and proposes its five most likely calculations. A claim is supported when the calculations that confirm it hold at least 8% of the probability. A wrong calculation almost never gives the claimed number by chance, so one that does is strong evidence.
- **Direct verifiers** (`models/advanced.py`): ModernBERT-base with a two-class head, and Qwen3-1.7B that answers True or False, both zero-shot and fine-tuned.
- **Baselines** (`models/baseline.py`): a logistic regression that sees only the claim, and a blind search that tries simple formulas on all the numbers of the evidence.

**Hyperparameters** were chosen on the dev set only.

| Part | Values tried | Kept |
|---|---|---|
| BM25 `k1`, `b` | 5 × 4 grid | 0.6, 1.0 |
| Dense weight, page weight | 11 × 5 grid | 0.6, 0.25 |
| Claim-only `C` | 0.01, 0.1, 1, 10 | 0.01 |
| Number search: passages, same passage | 5 × 2 grid | 3, no |
| Passages read by the final system | 10, 20 | 20 |
| Share of the probability needed to accept a claim | 0.02 to 0.80 | 0.08 |

The neural models use standard values: LoRA rank 16 and learning rate 1e-4 for Qwen, learning rate 3e-5 for ModernBERT. ModernBERT was stopped during its third epoch because its loss stayed at the level of a random guess; the best epoch on dev, the second, is kept.

## Training

```bash
python -m src.encode_corpus && python -m src.run_retrieval      # retrieval, on CPU
python -m src.run_baselines                                     # the two baselines, on CPU
python -m src.train_calculator --seed 0                         # main model, on GPU
python -m src.candidates --run results/calculator_retrieved_s0   # five calculations per claim, on GPU
python -m src.training --model modernbert                       # direct verifiers, on GPU
python -m src.training --model qwen
python -m src.training --model qwen --zero-shot
```

Add `--config configs/fast_gpu.yaml` on a GPU with 24 GB or more, and `--output results/runs` to analyse a run. Training resumes by itself after an interruption. [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) runs everything on Google Colab.

## Evaluation

```bash
python -m src.analysis --runs results/runs      # tables, tests, errors and figures
```

| System | Dev | Test | Test with the right passages |
|---|---|---|---|
| Claim only (logistic regression) | 53.6% | 52.5% |  |
| Number search (no model) | 56.8% | 57.1% | 65.1% |
| ModernBERT, True/False | 50.2% | 50.9% | 50.1% |
| Qwen3 zero-shot, True/False | 50.3% | 50.0% | 49.9% |
| Qwen3 fine-tuned, True/False | 49.8% | 50.4% | 51.1% |
| Qwen3 zero-shot + calculator | 50.0% | 50.0% | 50.0% |
| Qwen3 fine-tuned + calculator | 78.5% | 78.0% | 89.4% |
| **Same, 5 calculations, 20 passages** | **86.8%** | **85.0%** |  |

**Metrics.** The main metric is accuracy, because half of the claims are true: a coin gets 50%. We add macro-F1, and the share of claims that can be answered with at most 10% of errors, because a wrong answer costs more than no answer (82% for the final system). Systems are compared on the same claims with an exact McNemar test and Holm's correction, and the 95% intervals resample companies. The final system beats the number search by 27.9 points [24.4, 31.4] and the version with one calculation by 7.0 points [5.4, 8.6].

**Ablations** (same trained model):

| Version | Dev | Test |
|-|-|-|
| First version: 1 calculation, 10 passages | 77.5% | 77.4% |
| + differences of unit accepted | 78.5% | 78.0% |
| + 20 passages | 80.3% | 79.7% |
| + 5 calculations (final) | 86.8% | 85.0% |

**What we learn.** Small models do not do this arithmetic in their head: direct answers stay at chance even with the right passages. With one calculation, the system refuted 98% of the false claims but accepted only 57% of the true ones, because any mistake leads to "refuted". Five calculations raise the second number to 74%.

**Errors.** All 241 errors of the final system are sorted by cause: 96 because a passage was not found, 87 because the model took another row or year, 32 because the right calculation was judged too unlikely, 20 because of the order of the numbers, and 6 others. When all the evidence is found, accuracy is 89.5%. See [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) and section 5 of the report.

## Demo

```bash
streamlit run app.py
```

Then open http://localhost:8501. The demo checks one claim, a file of claims, or a claim about your own report (PDF or text). It shows the verdict and its confidence, the calculation step by step, the passages with the numbers used circled in red, the time taken and the size of the model. Examples are included. A claim takes about 13 seconds on two CPU cores, without a GPU. Below 70% confidence the system answers *Can't say*. A sentence without a number, or about an unknown company, gets an explanation instead of a verdict.

![The demo](results/figures/demo.png)

**Online version: https://does-it-add-up.streamlit.app**. Free hosting has too little memory for the model, so `online/app.py` shows the saved answers of the final system on the 1,612 test claims: pick a company and a claim, and see the calculation, the evidence and the verdict. `python -m src.export_online` prepares its data.

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project
```

The image downloads the models during the build, so the demo then runs without internet. Give Docker at least 8 GB of memory.

## Project Structure

```
├── app.py                      Streamlit demo
├── online/                     light version of the demo for free hosting
├── configs/                    settings, demo examples
├── data/
│   ├── raw/                    downloaded files (not in git)
│   ├── processed/              claims, passages, retrieved evidence
│   ├── recent/                 three annual results of 2025
│   └── scripts/                download, claims, leakage checks
├── models/
│   ├── baseline.py             claim-only classifier, number search
│   ├── advanced.py             ModernBERT and Qwen verifiers
│   └── utils.py                size and weights helpers
├── src/
│   ├── claims.py               question to claim, false twins
│   ├── programs.py             parse and execute a calculation
│   ├── calculator.py           compare a result with a claim
│   ├── retrieval.py, dense.py  BM25 and dense search
│   ├── preprocessing.py        what each verifier reads
│   ├── training.py             direct verifiers
│   ├── train_calculator.py     calculator verifier
│   ├── candidates.py           several calculations and the decision rule
│   ├── evaluation.py           metrics and statistical tests
│   ├── analysis.py             tables, error categories, figures
│   ├── own_report.py           passages from a PDF or text file
│   ├── check_recent.py         check on the 2025 results
│   ├── display.py              display shared by the two demos
│   └── inference.py            full pipeline used by the demo
├── notebooks/                  exploration, analysis, training on Colab
├── checkpoints/                trained adapters of the main model
├── report/                     sources of the report (sh report/build.sh)
├── results/                    predictions, summary, figures
├── tests/                      unit tests
├── Dockerfile
└── report.pdf
```

## Future Work

- **Real claims**: ours come from templates. Sentences from press articles or earnings calls would be a harder and more useful test.
- **Better evidence**: retrieve whole tables rather than rows, or let the model ask for a second search when a number is missing.
- **More kinds of claims**: comparisons ("higher than"), counts, and claims about several reports.
- **External test**: FinDVer has long filings and claims written by experts. `data/scripts/build_findver.py` prepares it.

## References

- Chen et al. (2021). *FinQA: A Dataset of Numerical Reasoning over Financial Data.* EMNLP.
- Zhao et al. (2024). *FinDVer: Explainable Claim Verification over Long and Hybrid-Content Financial Documents.* EMNLP.
- Thorne et al. (2018). *FEVER: a Large-scale Dataset for Fact Extraction and VERification.* NAACL.
- Gao et al. (2023). *PAL: Program-aided Language Models.* ICML.
- Yang et al. (2025). *Qwen3 Technical Report.* arXiv:2505.09388.
- Warner et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder.* arXiv:2412.13663.
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
- Xiao et al. (2024). *C-Pack: Packed Resources For General Chinese Embeddings.* SIGIR.

The full list is in [`report.pdf`](report.pdf).
