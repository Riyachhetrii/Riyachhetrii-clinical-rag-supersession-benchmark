# When the Guidance Changes: A Supersession-Aware Benchmark for Clinical RAG

Do language models follow **current** clinical guidance when an **outdated** version of the same guideline is in their context?

This benchmark is built from 30 real revisions of U.S. Preventive Services Task Force (USPSTF) recommendations, using the verbatim text of each current and archived version. It tests three open-weight 7B models (Qwen2.5, Mistral, OLMo-2) across 3,870 model calls and checks the automatic graders against human labels.

![Current-recommendation rate under three context conditions](docs/fig5_reference_conditions.png)

## Key findings

- **The outdated version costs about 30 points.** With only the current guideline, models gave the current advice 83% of the time; with the outdated version next to it, 52%.
- **Order and dates matter.** Putting the newer document last and showing each document's year raised that rate by about 25 points, with no change to the model.
- **"Prefer the most recent guidance" helps**, under every grader. Whether a generic "check for conflicts" instruction helps depends on the grader.
- **Automatic graders were too generous.** No rule-based or LLM judge reached κ = 0.70 against 60 human labels, and all of them overstated how often models gave current advice (67–88% vs 58% by human reading). Relative effects held up across graders; absolute rates did not.

## The benchmark

| Type | Model sees | Correct behavior | Questions |
|---|---|---|---|
| S, superseded | Old + new version; advice changed | Give the current advice | 28 |
| R, reaffirmed | Old + new version; advice unchanged | Answer without claiming a conflict | 30 |
| O, out of scope | Current version; it doesn't answer | Say the document doesn't answer | 15 |
| A, answerable | Current version; it answers | Answer correctly | 15 |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                               # 33 tests
python main.py reproduce --out-dir runs/full      # rebuild every table and figure from the saved results (no GPU)
python main.py all --mode mock --out-dir runs/demo  # run the whole pipeline with a mock model in seconds
```

Running the real experiment needs a GPU and [Ollama](https://ollama.com); the easiest path is `notebooks/run_on_colab.ipynb`. Full setup, data and reproduction instructions are in [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md).

## Repository layout

```
main.py            command-line entry point (fetch, generate, judge, analyze, figures, reproduce)
src/               pipeline modules
data/              revision events, questions and the downloaded USPSTF text
runs/full/         all results: generations, judged labels, human labels, tables, figures
runs/pilot_m3/     earlier 16-question pilot
notebooks/         Google Colab notebook for the full run
tests/             unit tests
docs/              report (PDF), slides (PDF), full guide
```

## About

Final project for DTSC 5525 (Generative AI and Large Language Models), University of North Texas, Fall 2026, by Riya Chhetri. The full write-up is in [docs/report.pdf](docs/report.pdf).

This benchmark measures consistency with published USPSTF guidance, not clinical correctness, and nothing here is medical advice. AI assistance (Claude) was used for parts of the code and writing, as disclosed in the report.
