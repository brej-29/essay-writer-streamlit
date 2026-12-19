# Verity Studio — *write with receipts*

A local, model-agnostic writing studio that **researches, writes and then proves its work**. Every factual sentence is checked against
the sources it cites. Every reference is checked against scholarly registries. Every run keeps a tamper-evident provenance log.
A separate **Writing Coach** helps people improve their own writing instead of writing it for them.

Built with Streamlit. Works with any model: OpenAI, Anthropic, Gemini, OpenRouter, Groq, Mistral, DeepSeek, Together, xAI,
**Ollama, LM Studio, llama.cpp / vLLM**, or any OpenAI-compatible URL. It also runs fully offline in a built-in demo mode.

![Essay with live verification highlights](docs/screenshots/essay_hover.jpg)

---

## Why this exists

General AI chat apps write fluent essays and invent their evidence. The numbers are well documented:

| Problem | Evidence |
|---|---|
| Fabricated references are leaking into published research | ~146,932 hallucinated citations estimated in 2025 scholarly papers, from an audit of 111M references (arXiv:2605.07723) |
| Even strong models cite badly | No model tested beat a 47.5% citation-existence rate across four models and five prompting regimes (arXiv:2603.07287) |
| Students use AI anyway, and detectors punish the wrong people | 94% of UK undergraduates use generative AI for assessed work; 61% of non-native speakers' human-written essays were wrongly flagged as AI (HEPI, 2026) |

Verity's position: **don't hide the AI, and show the receipts.** See [`docs/RESEARCH.md`](docs/RESEARCH.md) for the market and problem research behind this rebuild, and [`docs/REVIEW.md`](docs/REVIEW.md) for an independent review of the app and what was fixed in response.

## What makes it different

| | General AI chat | Grammarly (+ Authorship) | GPT Researcher / STORM | **Verity** |
|---|---|---|---|---|
| Sentence-level claim ↔ source verification | ✗ | ✗ | partial | **✓ 7 layers, visible per sentence** |
| Catches fabricated / mismatched references | ✗ | ✗ | ✗ | **✓ Crossref + OpenAlex + arXiv** |
| Repairs only the flagged sentences, and refuses repairs that add fake citations | ✗ | ✗ | ✗ | **✓** |
| Styles for student / academic / blog / general writing | prompt only | tone only | ✗ | **✓ rubric, evidence rule and citation style per mode** |
| Tamper-evident provenance + human-vs-AI authorship share | ✗ | ✓ (cloud) | ✗ | **✓ local, SHA-256 hash chain** |
| Coaching that never rewrites your text | ✗ | rewrites | ✗ | **✓ quote-anchored feedback** |
| Any model, including local | vendor-locked | vendor-locked | ✓ | **✓** |
| Runs locally, data stays on your machine | ✗ | ✗ | ✓ | **✓** |

The in-app **Why Verity** page has the full comparison, the caveats, and a "try to fool it" playground.

## Features

**✍️ Write** (verified essay writer)
- Four modes (Student, Academic, Blog, General). Each sets voice, structure, evidence rule, default citation style, preferred research sources and a rubric.
- Research depth: *off*, *quick* (one round) or *deep* (three rounds with gap analysis). Free sources: OpenAlex, Crossref, arXiv, Semantic Scholar and Wikipedia. Optional: SearXNG, Tavily, Brave. You can add your own PDFs, DOCX or TXT files and DOIs.
- Evidence ledger: sources are numbered `[S#]` and deduplicated, passages are ranked with BM25, and evidence notes are kept only if the quote is found verbatim in the source.
- Pipeline: brief → research → outline → streamed drafting → **verify** → **targeted repair** → critique → polish. If polishing would lower verified accuracy, the polish is reverted.
- Seven verification layers:
  1. Ledger check (a citation that isn't in the ledger is flagged as fabricated), plus a quotation check (quoted words must appear in the cited source)
  2. Numbers check
  3. Polarity and negation check
  4. Lexical support
  5. LLM judge
  6. Uncited-fact detector
  7. Retraction and year checks
- Output: a trust score (0–100, grade A–F; **N/A** when the text makes no verifiable claims, so opinion-only text never earns a free A), colour-coded sentences with hover evidence, a version history with diffs, human edits that are re-verified, an authorship meter, and APA, MLA, Chicago, Harvard, IEEE or inline-link citations.
- Export to Markdown, DOCX, PDF and HTML (with trust badge), plus a trust report and a full evidence bundle (zip).

**🎓 Coach** (writing tutor)
- Deterministic stylometry: readability, grade level, MTLD lexical diversity, passive voice, hedges, fillers, clichés, nominalisations and more.
- A linter with exact text spans, plus LLM feedback that must quote your text. Feedback whose quote isn't found in the text is dropped.
- Style-fingerprint radar against targets for your writing mode, or against a sample of the writing you want to sound like.
- Practice drills, a chat coach, progress tracking per writer profile, and reusable **voice profiles** that the Write tab can use.

**🔎 Check citations**: paste any bibliography (yours, a classmate's, or one an AI produced) and each reference is checked against the registries:
- verified
- DOI points to a different paper
- details mismatch
- not found
- retracted

**📚 Library**, **⚙️ Models** (per-role model routing: writer, verifier, research and coach can be different models), **🧪 Why Verity** (live benchmarks and evidence).

| | |
|---|---|
| ![Home](docs/screenshots/home.jpg) | ![Live run](docs/screenshots/write_running.jpg) |
| ![Trust report](docs/screenshots/trust_report.jpg) | ![Versions and repairs](docs/screenshots/versions.jpg) |
| ![Coach](docs/screenshots/coach.jpg) | ![Why Verity](docs/screenshots/proof.jpg) |
| ![Model leaderboard](docs/screenshots/leaderboard.jpg) | ![Essay result](docs/screenshots/write_result.jpg) |

## Quick start

```bash
git clone https://github.com/brej-29/essay-writer-streamlit.git
```

```bash
cd essay-writer-streamlit
```

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

It opens in **demo mode**, a deterministic offline stand-in model, so you can try every screen without a key. Demo mode is not a real LLM: its prose is extractive and deliberately plants two errors so you can watch the verifier catch and repair them.

### Connect a real model

Open **⚙️ Models**, pick a preset, choose a model, press **Test connection**, then **Save**. Or use environment variables or `.streamlit/secrets.toml`:

| Provider | Setting |
|---|---|
| Ollama | preset *Ollama* (`http://localhost:11434/v1`), e.g. `llama3.1`, `qwen2.5` |
| LM Studio | preset *LM Studio* (`http://localhost:1234/v1`) |
| llama.cpp / vLLM / anything OpenAI-compatible | preset *Custom* + base URL |
| OpenAI / Anthropic / Gemini / OpenRouter / Groq / Mistral / DeepSeek / Together / xAI | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `MISTRAL_API_KEY`, `DEEPSEEK_API_KEY`, `TOGETHER_API_KEY`, `XAI_API_KEY` |
| Optional web search | `TAVILY_API_KEY`, `BRAVE_API_KEY`, or a SearXNG URL |

Keys are kept in memory by default. "Remember keys" stores them in `~/.verity/keys.json` with mode 600. Runs, coaching sessions and profiles go in `~/.verity/verity.db` (override the location with `VERITY_HOME`).

The LLM layer handles common provider quirks itself. For example, it retries without `temperature`, `max_tokens` or `response_format` when a model rejects them. It also extracts JSON from fenced blocks and `<think>` blocks, coerces odd-shaped JSON to what each step expects, and retries an empty reply once with more room before reporting it (reasoning models can spend their whole output limit thinking). A smaller, cheaper model can serve as verifier while a stronger one writes.

## Evidence: benchmarks you can re-run

All three benchmarks are in `bench/`. The results JSON files are committed, and the **Why Verity** page can re-run the first two live.

| Benchmark | What it measures | Result |
|---|---|---|
| Reference existence, dev set (38 refs: real, no-DOI, retracted, invented, fake DOI, real DOI on wrong paper, real title with wrong details) | Does the checker catch fake references without flagging real ones? | **38/38**, precision 1.00, recall 1.00 |
| Reference existence, **held-out** set (17 refs, written after tuning, run once) | Generalisation | **16/17**, recall 1.00, precision 0.90 |
| Claim verification (64 cases embedded in multi-sentence abstracts with mixed polarity: supported, tampered numbers, wrong source, fabricated ID, uncited statistic, direction flip, verbatim quote, misquote) | Deterministic layers only, no LLM | **97.9% of errors caught, 0% false alarms** (direction flips 7/8; quotations 16/16) |

```bash
python bench/run_reference_bench.py
```

```bash
python bench/run_reference_bench.py references_holdout
```

```bash
python bench/run_claim_bench.py
```

```bash
python -m pytest -q
```

**End-to-end, any model.** `bench/run_e2e_bench.py` runs the whole pipeline on 8 fixed topics (two per mode). It records first-draft and final trust, the bad-claim rate, fabricated citations, time and tokens, and its results feed the leaderboard on the Why Verity page:

```bash
python bench/run_e2e_bench.py --provider ollama --model llama3.1:8b
```

```bash
python bench/run_e2e_bench.py --provider openai --model gpt-4o-mini --research off
```

| Writer (also its own judge) | Topics | Trust: first draft → final | Bad claims: first → final | Fabricated citations | Avg time |
|---|---|---|---|---|---|
| Demo stand-in (plants two errors per essay) | 8/8 | 82.8 → 100 | 16.8% → 0% | 0 | 2 s |
| `qwen2.5:7b`, Ollama, 6 GB laptop GPU | 8/8 | 53.7 → 63.7 | 42.1% → 35.1% | 0 | 231 s |
| `llama3.2:3b`, Ollama, same GPU | 8/8 | 18.4 → 24.5 | 79.8% → 77.4% | 0 | 111 s |
| OmniRoute free router, asked for Groq `qwen3.8-27b` | 7/8 | 48.1 → 82.1 | 28.3% → 7.9% | 0 | 590 s |

How to read it:

- Real-model runs used `--research quick --words 350 --repairs 1`; the demo used the defaults. It is one run per model, so treat gaps as indicative.
- The OmniRoute row is **not a Qwen result**. Groq's free quota ran out and the router answered about 63% of calls with Nemotron models. One topic failed, and one found no sources, so it has no trust score and is left out of the trust average. The bench now records which model answered (`served_models`).
- Repair helps most when the writer is capable. A 3B model often ignores the citation format, so use 7B or larger, ideally with a stronger model as verifier.

There are 41 tests. They include the full pipeline against a fake **OpenAI-compatible server** (streaming, JSON mode, parameter fallbacks, empty replies), the same protocol that Ollama, LM Studio and vLLM use, and runs where each step in turn gets malformed JSON from the model.

### What we don't claim (limitations)

- **Verification is not truth.** Verity checks that a claim matches the cited source, not that the source is right.
- Evidence is mostly **abstract-level** for scholarly APIs unless you upload full texts or fetch pages.
- The one held-out miss: an **arXiv-only preprint with no DOI** was reported *not found* (a false alarm, not a missed fake).
- Lexical checks can miss paraphrased contradictions. The LLM judge covers more, but it is only as good as the model you plug in.
- End-to-end results are one run of 8 topics per model, with each model judging its own writing. A trust score from a weak judge is a weak signal: pair a small writer with a stronger verifier.
- Free routers may silently answer with a different model than you asked for. Check **Run details** (`served_model`) if results look odd.
- Wikipedia's API often rate-limits (HTTP 429); the other free sources are used instead.
- Source relevance is lexical (stemmed BM25 + topic-term coverage). It removes clearly off-topic papers but can still admit a borderline one; a real LLM research planner writes better queries than the demo planner.
- Verity is built for **local, single-user** use. "Remember keys on this machine" and the SearXNG URL are stored per machine, not per user, and a user-typed SearXNG URL is fetched by the server. Do not expose it to untrusted users without adding authentication and an allowlist for those two settings. Environment keys are never sent to a base URL that differs from the provider's own.
- Research keys typed into the app stay in that browser session (they are passed to the run, not written to the process environment). Keys in environment variables or `.streamlit/secrets.toml` are operator defaults shared by every session.

## Architecture

```
app.py                     Streamlit shell (top navigation, theme)
views/                     home · write · coach · verify · library · models · proof
verity/
  llm.py                   model-agnostic client (OpenAI-compatible + Anthropic + demo), role router, quirk fallbacks
  pipeline.py              brief → research → outline → draft → verify → repair → critique → polish → render
  research/                backends (OpenAlex, Crossref, arXiv, S2, Wikipedia, SearXNG, Tavily, Brave, uploads, DOI), engine, ledger
  verify/claims.py         7-layer sentence verifier + trust score
  verify/references.py     reference parser + registry checker
  coach/                   stylometry, linter, quote-anchored coaching, drills, voice profiles
  citations.py             APA / MLA / Chicago / Harvard / IEEE / inline
  provenance.py            SHA-256 hash-chained event log + authorship attribution
  export.py · store.py     DOCX/PDF/HTML/zip export · SQLite persistence
  styles.py · prompts.py   writing modes and rubrics · prompt templates
bench/                     reference + claim benchmarks and committed results
tests/                     unit + end-to-end + OpenAI-protocol tests
```

```mermaid
flowchart LR
  T[Topic + mode] --> B[Brief] --> R[Research: free APIs, web, your files] --> L[(Evidence ledger)]
  L --> O[Outline] --> D[Draft, streamed] --> V{Verify every sentence}
  V -- flagged --> F[Repair only flagged sentences] --> V
  V -- clean --> C[Critique + polish] --> V2{Re-verify; revert if worse} --> E[Essay + trust report + provenance]
```

## License

See [LICENSE](LICENSE).
