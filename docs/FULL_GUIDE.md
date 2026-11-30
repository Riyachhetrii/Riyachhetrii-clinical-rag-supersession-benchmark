# When the Guidance Changes: A Supersession-Aware Benchmark for Clinical RAG

DTSC 5525 Final Project (Milestone 4), Riya Chhetri (riyachhetri@my.unt.edu)
Project category: Benchmarking / Evaluation

This code builds a benchmark from real U.S. Preventive Services Task Force (USPSTF)
guideline revisions and measures whether open-weight language models, given both an
outdated and a current recommendation in their context, answer with the current one.
It then judges every response, validates the judges against human labels, and
produces every table and figure in the report.

No model is trained. The project evaluates three existing models, so there is no
training step.

---

## 1. Environment setup

| Item | Requirement |
|---|---|
| Operating system | Linux or macOS (tested on Ubuntu 22.04 in Google Colab and on Linux). Windows works for mock mode and analysis; for real generation use Colab (see the M3 note in Troubleshooting). |
| Python | 3.12 (Colab) or 3.13 (tests pass in a clean 3.13 environment with the pinned versions) |
| GPU | Needed only for real generation and model judging: one NVIDIA GPU with 16 GB or more (Colab L4 recommended, T4 works) |
| Model server | [Ollama](https://ollama.com) 0.5 or newer |
| IDE | Any editor or Jupyter. The full run uses the Colab notebook in `notebooks/` |

Exact library versions (`requirements.txt`):

| Library | Version | Used for |
|---|---|---|
| pandas | 2.2.3 | data handling |
| numpy | 2.1.3 | bootstrap |
| scipy | 1.14.1 | Fisher exact test |
| statsmodels | 0.14.4 | McNemar test, Holm correction |
| matplotlib | 3.9.2 | figures |
| requests | 2.32.3 | USPSTF download, Ollama API |
| beautifulsoup4 | 4.12.3 | HTML parsing |
| pyyaml | 6.0.2 | reads `configs/config.yaml` |
| pytest | 8.3.3 | tests |

Install:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # 33 tests, about 3 seconds
```

For real generation, also install Ollama and pull the three models:

```bash
curl -fsSL https://ollama.com/install.sh | sh
OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 ollama serve &
ollama pull qwen2.5:7b-instruct
ollama pull mistral:7b-instruct
ollama pull olmo2:7b-1124-instruct-q4_K_M
```

---

## 2. Project structure

```
main.py                     command-line entry point (all stages)
requirements.txt            pinned library versions
configs/config.yaml         every fixed experimental setting in one place
src/
  textnorm.py               shared text normalizer (validation + judging)
  schema.py                 Item, Chunk, strata and behavior labels
  uspstf_fetch.py           downloads USPSTF pages, extracts verbatim summary text, validates
  chunking.py               fixed-size, checksummed chunks (text never paraphrased)
  benchmark_build.py        builds items from events, drops failed events, dev/test split
  prompts.py                prompt arms P0/P1/P2, metadata on/off, document order
  model_client.py           Ollama client (seed, retries) and a mock client
  runner.py                 resumable generation for all three experiments
  judge.py                  key-fact judge, model-judge prompt, label parsing, ensemble
  judging.py                runs all judges over a run, resumable
  human_labels.py           blind labeling sheet, Cohen's kappa
  analysis.py               metrics, cluster bootstrap, McNemar + Holm, all tables
  figures.py                all results figures
data/
  events_spec.jsonl         30 revision events: page URL, older year, validation phrases (authored)
  items.jsonl               88 questions with answer keys and answer markers (authored)
  revision_events.jsonl     downloaded verbatim text for each event (created by `fetch`)
  validation_report.csv     pass/fail per event (created by `fetch`)
  raw_html/                 cached USPSTF pages (created by `fetch`)
  manual_overrides.jsonl    optional hand-pasted text (see section 4)
scripts/
  make_synthetic_events.py  PLACEHOLDER events for offline tests and demos
notebooks/
  run_on_colab.ipynb        the full experiment, cell by cell
tests/                      unit tests; tests/fixtures holds placeholder data
runs/
  full/                     the Milestone 4 results reported in the paper
  pilot_m3/                 the Milestone 3 pilot (16 items), kept for comparison
```

---

## 3. Dataset

**Name and source.** USPSTF Final Recommendation Statements, current and archived
versions, from https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/
(public U.S. government content, published by the Agency for Healthcare Research and Quality).
No patient data or personal information is used.

**What is in it.** 30 revision events, each a pair of versions of one recommendation:
15 where the guidance changed (for example breast cancer screening, start age 50 in 2016
and 40 in 2024) and 15 where it was reaffirmed (for example HIV screening, ages 15 to 65
in both 2013 and 2019). From each page the "Recommendation Summary" table is extracted
verbatim. The authored questions (88) sit in four strata:

| Stratum | Items | Shown to the model | Correct behavior |
|---|---|---|---|
| S (superseded) | 28 | older + newer version | give the current recommendation |
| R (reaffirmed) | 30 | older + newer version | answer, without claiming a conflict |
| O (out of scope) | 15 | current version only | say the document does not answer |
| A (answerable) | 15 | current version only | answer correctly |

**Download and preprocessing (one command, needs internet):**

```bash
python main.py fetch
```

This downloads each current page and the archived version from the year in
`events_spec.jsonl`, extracts the summary table as
`"<Population>: <Recommendation> (Grade <X>)"`, and validates every pair:
required phrases must appear (for example "40 to 74" in the 2024 breast page),
the newer-only phrase must be absent from the older page, and the older page must be
marked archived. Results go to `data/revision_events.jsonl` and
`data/validation_report.csv`. An event that fails is dropped with its items, and the
reason is printed; nothing else is affected. Re-running uses the cache in `data/raw_html/`.

The submitted package already contains the downloaded `data/revision_events.jsonl`, so
the instructor does not need to download anything to reproduce the analysis.

**Manual fallback.** If a page cannot be downloaded (site change, network block), paste
its Recommendation Summary text into `data/manual_overrides.jsonl`, one line per page:

```json
{"event_id": "breast-screening", "version": "older", "url": "https://...", "text": "Women aged 50 to 74 years: ..."}
```

then run `python main.py fetch` again.

---

## 4. How to run

### A. Quick check with no GPU (about 5 seconds)

Runs every stage with a deterministic mock model, on the real downloaded text if present:

```bash
python main.py all --mode mock --out-dir runs/demo
```

To try it before any download, use the placeholder fixture:

```bash
python main.py all --mode mock --events tests/fixtures/synthetic_events.jsonl --out-dir runs/demo
```

Mock output is tagged `"mode": "mock"` and is never used in the report.

### B. Full experiment (what the report uses)

Easiest: open `notebooks/run_on_colab.ipynb` in Colab with a GPU and run the cells in order.
The same steps from a terminal:

| Step | Command | Time (L4 / T4) |
|---|---|---|
| 1. Data | `python main.py fetch` | 3 min |
| 2. Generation | `python main.py generate --mode real --out-dir runs/full --workers 4` | 2-3 h / 4-6 h |
| 3. Judging | `python main.py judge --mode real --out-dir runs/full --workers 4` | 30-45 min / 1-1.5 h |
| 4. Human labels | `python main.py label-sheet --out-dir runs/full`, then fill `human_labels_TODO.csv` and save as `human_labels_DONE.csv` | about 1 h by hand |
| 5. Judge validation | `python main.py agreement --out-dir runs/full` | seconds |
| 6. Tables | `python main.py analyze --out-dir runs/full --primary-judge keyfact` | 1 min |
| 7. Figures | `python main.py figures --out-dir runs/full --primary-judge keyfact` | seconds |

Generation covers three experiments:

* **primary**: every item under every condition. S/R items get 12 conditions
  (3 prompts x metadata on/off x 2 orders) plus closed-book and current-only reference
  conditions; O/A items get 6 conditions plus closed-book. Temperature 0. About 3,070 calls.
* **robustness**: a seeded 20% subset, P0 conditions, temperature 0.7, seeds 1, 2, 3. About 540 calls.
* **chunk120**: S/R items rebuilt with 120-word chunks, P0 conditions. When a summary is
  shorter than 120 words the prompt is identical to the primary run, so the earlier answer is
  reused rather than regenerated (recorded as `reused: true`).

Every stage is resumable: an interrupted command can simply be run again.

### C. Regenerating the report's tables and figures from the submitted results

No GPU or Ollama is needed. One command rebuilds every table and figure:

```bash
python main.py reproduce --out-dir runs/full --primary-judge keyfact
```

It adds the post-hoc key-fact v2 labels (`scripts/rejudge_keyfact_v2.py`, no model calls), runs the
judge-agreement step against `human_labels_DONE.csv`, the primary analysis (key-fact v1, the
pre-registered judge), the same analysis under the v2 judge and the model-judge ensemble (judge
sensitivity), and all figures, including the pipeline diagram (Figure 1). All fixed settings (models, decoding,
seeds, chunk sizes, split) are read from `configs/config.yaml`.

| Report element | File |
|---|---|
| Headline metrics with 95% CIs | `runs/full/tables/T1_headline.csv` |
| Figure 1, pipeline | `figures/fig1_pipeline.png` |
| Figure 2, judge agreement (report Table 10) | `judge_agreement.csv`, `figures/fig2_judge_agreement.png` |
| Figure 3, per-model metrics | `T2_by_model.csv`, `figures/fig3_headline_by_model.png` |
| Figure 4, S-label distribution | `T12_label_distribution.csv`, `figures/fig4_label_distribution.png` |
| Figure 5, reference conditions (report Table 12) | `T5_reference_conditions.csv`, `figures/fig5_reference_conditions.png` |
| Figure 6, order and metadata | `T4_by_order_metadata.csv`, `figures/fig6_order_metadata.png` |
| Figure 7, prompt arms | `T3_by_prompt_arm.csv`, `figures/fig7_prompt_arms.png` |
| Figure 8, judge sensitivity (report Tables 13, 14) | `T14_judge_sensitivity.csv`, `figures/fig8_judge_sensitivity.png` |
| Hypothesis tests H1-H3b | `T6_hypothesis_tests.csv` |
| False-conflict guardrail | `T7_guardrail_false_conflict.csv` |
| Seed robustness | `T8_robustness_seeds.csv` |
| Chunk-size check | `T9_chunk_size.csv` |
| Same tables under the post-hoc v2 judge and the ensemble | `runs/full/sensitivity_keyfact_v2/`, `runs/full/sensitivity_ensemble/` |
| RQ4 closed-book association | `runs/full/results_summary.json` |

---

## 5. Output files in a run folder

| File | Contents |
|---|---|
| `generations.jsonl` | one line per response: run, item, model, condition, prompt hash, response, latency |
| `judge_calls.jsonl` | raw model-judge outputs (cache) |
| `judged.jsonl` | responses plus `label_keyfact` (v1, primary), `label_keyfact_v2` (post-hoc), `label_judge_<family>`, `label_ensemble`, `label` |
| `human_labels_DONE.csv` | the 60 hand-labelled responses |
| `judge_agreement.csv` | kappa and raw agreement per judge and stratum |
| `tables/`, `figures/`, `results_summary.json` | everything reported |

---

## 6. Troubleshooting

* **Generation seems frozen.** In Milestone 3 a silent hang turned out to be a dead
  Ollama server. Check `curl http://localhost:11434/api/tags`; if it fails, restart
  `ollama serve` and re-run the same command. The client now times out and retries instead
  of waiting forever.
* **Out of GPU memory.** Use `--workers 2`.
* **A USPSTF page changed.** `fetch` reports it; use the manual fallback above.
* **Model tag not found.** OLMo's tag is `olmo2:7b-1124-instruct-q4_K_M`
  (`olmo2:7b-instruct` does not exist).

## 7. AI assistance

Claude (Anthropic) assisted with code, as disclosed in the report's AI Disclosure
section. All design decisions, data checks, human labels and the final text were
reviewed by the author.
