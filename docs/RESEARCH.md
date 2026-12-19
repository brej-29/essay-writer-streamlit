# Essay Writer: relevance research and rebuild options

Date: 2026-12-10. Status: research only, no code changed.
Source quality: most external claims come from web search summaries (several are preprints, vendor pages or blogs). I did not open the full papers. Treat numbers as indicative.

## 1. What the current project is

A Streamlit app: topic in, essay out. A LangGraph loop runs planner, Tavily research, writer, critique, more research, revision. It has live streaming, DOCX/PDF/MD/TXT export, a ZIP bundle and LangSmith feedback (about 900 lines in `core/`).

Weaknesses as a product:

- **Not local.** It needs an OpenAI key, a Tavily key and optionally LangSmith. Secrets live in Streamlit secrets.
- **Models are hard-coded** to four OpenAI names (`app.py:42`).
- **Nothing is grounded.** Research notes are pasted into the prompt. Essays have no verified citations or bibliography.
- **No persistence.** Run history lives only in the session.
- **It is a commodity.** "Topic in, essay out" is now a built-in feature of every chatbot. As a standalone tool it is no longer relevant.

The reusable parts are the multi-step graph idea, the exporters and the ZIP bundler.

## 2. Problems people face in this domain

1. **Fabricated citations.**
   - A May 2026 audit of 111M references found at least [146,932 hallucinated citations in 2025 alone](https://arxiv.org/abs/2605.07723).
   - A 13-LLM benchmark ([GhostCite](https://arxiv.org/html/2602.06718)) found 76.7% of reviewers do not thoroughly check references.
   - Another study found [no model above a 0.475 citation existence rate](https://arxiv.org/pdf/2603.07287).
   - A two-stage check against authoritative records [raised field accuracy to 91.5%](https://arxiv.org/html/2604.03159v1).
   - An essay writer that never verifies its sources reproduces this problem.
2. **AI detectors and false accusations.**
   - HEPI reports seven detectors [wrongly flagged 61% of non-native-speaker essays](https://www.hepi.ac.uk/2026/08/27/ai-detectors-and-the-fairness-gap-read-the-evidence-before-you-trust-the-score/) on average.
   - THE reports [detectors are inconsistent and disagree with each other](https://www.timeshighereducation.com/news/inconsistent-ai-detection-should-prompt-assessment-rethink).
   - HEPI's 2026 survey found 94% of UK undergraduates use generative AI for assessed work, and students fear wrongful accusation.
3. **Proving the writing process.** Tools like [Grammarly Authorship](https://www.grammarly.com/edu/authorship) and the [Process Feedback add-on](https://addons.mozilla.org/en-US/firefox/addon/process-feedback-google-docs/) log typed vs pasted vs AI text. They are proprietary and cloud-bound, and process logs can be gamed. The need is clear.
4. **Privacy and cost.** Student drafts, research notes and unpublished work go to third-party APIs. Hosted deep research can cost [$5 to $30 per session](https://www.digitalapplied.com/blog/open-source-deep-research-agents-2026-guide) in tokens.
5. **Long-form quality.** One-shot essays are generic. Quality comes from outlines, grounded sources and revision, which is what the old graph tried to do.

## 3. Existing tools (competition)

| Tool | What it does | Gap |
|---|---|---|
| [GPT Researcher](https://docsearch.algolia.com/mcp/docs/repo/assafelovic/gpt-researcher) | Planner/executor report generation, web + local docs | Report generator, not an editor. No verification step and no authorship trail. |
| [Stanford STORM](https://towardsdatascience.com/running-the-storm-ai-research-system-with-your-local-documents-e413ea2ae064) | Pre-writing research and outlines, can use open models and a local doc store | Research tool aimed at Wikipedia-style articles. |
| [Local Deep Research](https://pypi.org/project/local-deep-research/1.9.0/) | Private, iterative research with Ollama or LM Studio, cited markdown | Research reports, not essay drafting or citation checking. |
| [Zotero RAG Assistant](https://github.com/aahepburn/Zotero-RAG-Assistant) | Chat with your Zotero library, local models, shows source passages | Q&A, not writing. |
| [prose-ai](https://github.com/xero/prose-ai), [WriteTank](https://devpost.com/software/writetank) | Local AI editor, Ollama based | Little or no grounding or source verification. |
| [Grammarly Authorship](https://www.grammarly.com/edu/authorship) | Process provenance | Closed, cloud, not open source. |

Gap I see: I found nothing that combines local-first, source-grounded drafting with a citation verifier and a writing-process record. This is based on a few searches only, so I may have missed something.

## 4. Rebuild options

All options keep the existing LangGraph idea but swap the backends:
- LLM: Ollama or LM Studio, with OpenAI-compatible API as optional fallback.
- Search: SearXNG or DuckDuckGo instead of Tavily, plus OpenAlex/Crossref (free, no key) for scholarly sources.
- Storage: SQLite.

**A. "Verified Essay Studio" (recommended).** A local app where you give a topic or thesis. It retrieves real sources (OpenAlex/Crossref/web), drafts with inline citations bound to retrieved passages, then runs a verifier that checks every citation exists and supports the sentence. Unsupported claims are flagged. Exports DOCX/PDF with a real bibliography.
- Solves: fabricated citations (the best-evidenced problem above).
- Reuses: graph, exporters, ZIP bundle.
- Risk: small local models verify claims poorly. Needs an eval set.

**B. "Human-in-the-loop writing coach with a provenance log."** A local editor where the AI critiques, outlines and suggests instead of writing the essay. Every edit is logged as typed, pasted or AI-suggested and exported as a process report.
- Solves: authorship proof and the detector false-accusation problem.
- Risk: the niche is contested by Grammarly. Weaker "wow" demo. Bigger front-end build (editor component).

**C. "Citation checker" as a standalone tool.** Paste a draft or `.bib`. It checks every reference against Crossref/OpenAlex and reports fake, mismatched or retracted entries and claim-support.
- Solves: the same core problem, with the smallest scope.
- Risk: narrow, and others will build it. It is a good first milestone of A rather than a product alone.

**D. Plug into existing agents.** Wrap GPT Researcher or Local Deep Research and add only the essay layer. Fastest, but the project becomes mostly glue and has little unique value.

## 5. Recommendation

Build A, and ship C first as its first milestone, because verification is the hard and differentiating part. Add B's provenance log later as a cheap add-on (log which text came from the model).

Suggested stack: Python, Streamlit (keep it, the app already runs locally with `streamlit run`), LangGraph, Ollama (default model chosen by hardware tier), SQLite, OpenAlex + Crossref + SearXNG, python-docx/ReportLab exporters (existing).

## 6. Open questions for you

1. Primary user: students, academics, or general writers? This changes how strict the citation checking should be.
2. Hardware: what GPU or RAM do you have for local models? It decides which Ollama models are realistic.
3. Is "no API keys needed" a hard requirement, or is an optional cloud fallback fine?
4. Is this a portfolio piece or a product you want users for?

## 7. Proposed next steps (not started)

1. Pick option (A/B/C/D).
2. Prototype the citation verifier against 20 to 30 real and fabricated references, to measure whether a local model can do it well enough.
3. Port the LLM and search layers to Ollama and SearXNG, behind a provider interface.
4. Add SQLite persistence, then the verified-citation pipeline, then exports.
