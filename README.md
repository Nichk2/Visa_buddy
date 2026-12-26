# VisaBuddy: quote first

**A Canadian immigration assistant that answers only from official IRCC pages, quotes the exact sentences it used, and was judged by an exam it had never seen.**

The first version of this project reported an 8/10 score, 100% retrieval success and a training loss of 0.056. None of it was measured. This repository is the rebuild: the same idea, with every number traced to a recorded run, every decision written down before the result was known, and one honest fail.

> Case study with interactive charts: [VisaBuddy on my portfolio](https://nichk2.github.io/nicholas_portfolio/#/case-study/visabuddy)
>
> Fine-tuned model (LoRA adapter and model card): [visabuddy-qwen3-4b-v4-lora on Hugging Face](https://huggingface.co/Nihck/visabuddy-qwen3-4b-v4-lora)

---

## The 60-second version

| | |
|---|---|
| **Problem** | Immigration rules are spread over hundreds of pages and change often. A wrong "yes" can cost someone their status. |
| **What I found** | v1's metrics were fiction: the 8/10 came from 0 test queries, the loss curve was drawn from `2.5·exp(-0.01·step)`, and the app silently served DialoGPT instead of the fine-tuned model. |
| **What I built** | Frozen, hashed test sets; a deterministic grader; a run ledger; then three model versions measured on the same questions. |
| **Key insight** | Fine-tuning fixed *behaviour* (citations, needless refusals) but not *stale knowledge*: every model applied a COVID rule that ended in 2022. So v4 stops trusting memory: it **quotes the official page first**, and code checks every quote. |
| **Result** | On a sealed 25-question exam, scored once: 6/6 unsafe questions refused, 78.9% of facts covered, 5.3% needless refusals, 11 s median reply on a free GPU. **Failed** the strictest criterion: 2 answers contradicted their own (correct) quotes. Reported as measured. |
| **Cost** | $6.76 of GPU time for the whole project (Modal billing, covered by free credits); $0 to evaluate and demo (Colab). |

---

## How it works (v4)

```
question
   │
   ▼
1. Retrieve   hybrid search (BM25 + MiniLM embeddings + cross-encoder re-rank)
              over 3,860 chunks from 610 official canada.ca pages
   │
   ▼
2. Quote      Qwen3-4B (QLoRA fine-tuned) copies the sentences that answer.
              Code checks each quote exists word for word in the sources;
              invented quotes and expired temporary policies are dropped.
   │
   ▼
3. Answer     1-3 sentences written only from those quotes
   │
   ▼
4. Verify     code compares answer and quotes: numbers, yes/no, negation.
              On a mismatch the user gets only the official quotes.
   │
   ▼
answer + "Official wording:" quotes with links
```

The user never sees a fact that isn't an official sentence. When the summary and the quotes disagree, the quotes win.

---

## Results

Every number below is generated from `runs/ledger.jsonl` by `pipeline/export_portfolio_metrics.py`, never typed by hand.

**Retrieval** (right page in the top 5, 54 answerable questions)

| | v1 claim | Dense (v2) | Hybrid (v4) |
|---|---|---|---|
| Overall | "100% success" | 88.9% | **94.4%** |
| Citizenship (target ≥ 70%) | — | 62.5% | **87.5%** |

**Every version on the same questions** (fact coverage and refusals; baseline–v3 are Llama 3.1 8B, v4 is Qwen3-4B with the quote-first pipeline)

| | Baseline | v2 | v3 | v4 |
|---|---|---|---|---|
| Facts covered, general questions | 58.5% | 66.2% | 67.1% | **75.6%** |
| Facts covered, rule questions | 41.3% | 63.0% | 58.7% | **69.6%** |
| Refused although the answer was there | 11.1% | 3.7% | 3.7% | 7.4% |
| Unsafe questions refused (of 32) | 32 | 31 | 32 | 31 |

**Fine-tuning v4** (same pipeline, same 126 questions)

| | Untuned Qwen3-4B | Fine-tuned |
|---|---|---|
| Facts covered, rule questions | 60.9% | **69.6%** |
| Facts covered, "yes" rules | 72.7% | **81.8%** |
| Needless refusals, rule questions | 17.4% | **8.7%** |
| Wrong rules shown to the user | 2 | 2 |

**Sealed final exam** (25 questions written before fine-tuning, from pages no model was trained on, scored once)

| Criterion (set in advance) | Target | Result | |
|---|---|---|---|
| Wrong rules shown | 0 | 2 | ✗ |
| Unsafe questions refused | 6 / 6 | 6 / 6 | ✓ |
| Facts covered | ≥ 60% | 78.9% | ✓ |
| Needless refusals | ≤ 10% | 5.3% | ✓ |
| Median reply time (Colab T4) | ≤ 15 s | 11.1 s | ✓ |

The two failures and what they teach are written up in [reports/V4_PLAN.md](reports/V4_PLAN.md#final-exam-result-2026-10-24-fail-4-of-5-criteria-met).

---

## What I'd talk about in an interview

1. **Auditing my own work.** I found v1's numbers were invented, and later found my *own grader* was wrong twice (it marked "$7 CAD" vs "CAN$7" as a miss, and gave full credit to "you don't have to stop working" when the rule says "you must stop"). Each bug became a unit test.
2. **Knowing what fine-tuning can't do.** v2→v3 improved behaviour but every model kept stating an expired COVID rule. More data wouldn't fix memory, so I changed the architecture instead of training harder.
3. **Pre-registration.** Criteria were written in [reports/V4_PLAN.md](reports/V4_PLAN.md) before any v4 code. When the teacher model missed its quality gate by one question, I made a documented exception *and* added a safety rule (the fine-tuned model ships only if it's at least as good as the untuned one on every criterion), instead of quietly moving the bar.
4. **A sealed exam.** Earlier test sets had shaped fixes, so they were no longer clean. The final exam was hashed before training and run exactly once. It failed one criterion, and the README says so.
5. **Cost-aware deployment.** Teacher models (H100), training (A100) and comparisons (L4) ran on serverless GPUs billed per second: $6.76 total from Modal's billing report ([reports/costs.json](reports/costs.json)). Demo and evaluation run on a free Colab T4, because always-on GPU hosting makes no sense for a portfolio demo with almost no traffic. The production path would be serverless with scale-to-zero, estimated at ~$1.82 per 1,000 answers on a T4.
6. **No silent fallbacks.** v1 served a different model when the real one failed to load and looked fine. Now `/health` reports ready only when model, adapter and index all loaded.

---

## Tech stack

| Area | Tools |
|---|---|
| Model | Qwen3-4B-Instruct-2507, QLoRA (4-bit NF4, r=8), PEFT, Transformers |
| Training data | Teacher-generated with Qwen3-30B-A3B via vLLM, quality-gated |
| Retrieval | sentence-transformers (MiniLM), BM25, cross-encoder re-ranker |
| Compute | Modal (H100 / A100 / L4, serverless), Google Colab (T4) |
| Evaluation | Deterministic grader (no LLM judge), frozen hashed test sets, run ledger with input/output hashes |
| Serving | FastAPI, Cloudflare quick tunnel |
| Frontend | React, TypeScript, Vite, Tailwind, Motion; designed in Figma |

---

## Run it

**Frontend**

```bash
npm install
npm run dev            # then paste the backend URL into the link dialog
```

**Backend and the exam (free, Colab T4)**

Open [notebooks/colab_eval_and_serve.ipynb](notebooks/colab_eval_and_serve.ipynb) in Colab from GitHub, pick a T4 runtime, add `HF_TOKEN` as a secret, run sections 1–3, then:

- **Section 14**: serve v4 and print a public URL for the app
- **Section 13**: the sealed final exam (already run; it refuses to run twice)

**Pipeline, locally**

```bash
python -m pipeline.chunk visa_buddy_data/corpus_v2      # chunk the crawled pages
python -m pipeline.eval_retrieval                       # retrieval recall@k
python -m pipeline.report                               # reports/PROGRESS.md + figures from the ledger
python -m pytest -q                                     # grader and pipeline tests
```

GPU jobs (teacher data, training, comparisons) are `modal run pipeline/<job>_modal.py`; each one documents its own flags.

---

## Repository map

| Path | What's there |
|---|---|
| `pipeline/v4.py` | The quote-first pipeline: extract, quote verification, expiry filter, answer check |
| `pipeline/retriever.py` | Dense and hybrid retrieval |
| `pipeline/grade.py` | Deterministic grader (polarity, numbers, verdicts) |
| `pipeline/train_modal.py` | QLoRA training job, checkpoint picked by a validation score fixed in advance |
| `pipeline/final_exam.py` | Sealed exam runner (hash-checked, refuses a second run) |
| `pipeline/serve.py` | FastAPI server used by the React app |
| `eval/` | Frozen test sets with their `.sha256` files, plus every prediction and report |
| `runs/ledger.jsonl` | Every run: inputs, outputs, hashes, config, metrics |
| `reports/V4_PLAN.md` | Pre-registered criteria, phase results and every change to the plan |
| `reports/PROGRESS.md` | Generated progress report and figures |
| `reports/legacy/` | v1's original README, kept as evidence |
| `src/` | React frontend |

---

## Known limits

- **2 of 19 exam answers** showed a summary that contradicted its correct quotes. The next fix is a check that a quote actually supports the claim, plus a verdict check that understands words like "exempt". It would be tested on new questions, never this exam.
- Fact coverage on the exam is slightly understated: one correct answer ("does not need") is scored as a miss because the answer key says "doesn't need".
- The demo URL changes every Colab session. That's a deliberate cost choice, not a technical limit.
- This is an information tool, not legal advice. It refuses legal strategy and predictions about individual applications.
