# Independent review: findings and fixes

## How the review was done

A separate reviewer agent, with no access to the builder's reasoning, did the following:

- Drove every page and tab in a real browser at 1440, 1024 and 390 px wide.
- Ran two Write jobs on its own topics (Blog with quick research, Academic with deep research).
- Made a human edit, tried every export, and used the Coach on mediocre writing.
- Checked its own references, one of them fake.
- Read the code and ran the tests.

It was told to be skeptical and to rank issues P0 (broken or wrong), P1 (clearly hurts quality) and P2 (polish).

## Scores before the fixes

| Area | Score | Main reason |
|---|---|---|
| Overall | 6 | Polished, but the trust score could overstate what was verified |
| UI / visual design | 7.5 | Strong theme and hierarchy; some views broke down on small screens |
| UX / flow | 6 | Audience default stuck; the demo model's planted errors were not disclosed |
| Generation / harness | 4 | Off-topic sources, truncated topic, title-only "evidence", repeated quotes |
| Verification credibility | 4 | 100/A with nothing to check; direction flips passed on real abstracts |
| Coach | 5 | Good linter spans, but inflated rubric scores and boilerplate suggestions |
| Code quality | 6.5 | Syntax error on Python 3.11; keys sent back to the browser; UI overwrote committed benchmark files |
| Proof / differentiation | 6 | Honest limitations, but the benchmarks were easier than real abstracts |

The reviewer said these worked well:

- The citation checker got 4 of 4 of its own references right (APA, MLA and IEEE formats, plus a fake DOI).
- Hover evidence works.
- Re-verifying a human edit works: a fabricated `[S99]` was caught and an uncited statistic flagged.
- All six exports work, and the hash chain stays valid.

## What was fixed

| Issue (severity) | Fix | How it was checked |
|---|---|---|
| P0: trust score was 100/A when nothing could be verified | Score is now **N/A** when there are no checkable claims. The uncited-fact detector also catches superlative and causal claims ("leading cause of", "doubles the risk", "causes cancer"). | `test_opinion_not_penalised`, `test_superlative_causal_claims_need_citation` |
| P0: direction flips passed on real multi-sentence abstracts | Polarity is now compared with the **single source sentence that best matches the claim**, not the whole abstract. The claim benchmark now hides each finding inside a multi-sentence abstract whose other sentences contain both polarity words. | Benchmark still at 97.5% detection with 0 false alarms; `test_polarity_uses_best_aligned_sentence` |
| P0: Python 3.11 syntax error on the Coach page | Rewrote the nested f-string | Every file parses under `python3.11` |
| P1: off-topic sources cited (e.g. "Jewish Day School Education" in a smartphone-ban essay) | BM25 now stems words. Ranking adds weighted coverage of the core topic terms, with generic words weighted down. Candidates must contain most of the topic's specific terms; the bar is lowered to the best candidate's coverage so the ledger can't run empty. | Four live topics (smartphone bans, intermittent fasting, working from home, microplastics) now return on-topic sources; `test_stemming_and_topic_coverage_ranking` |
| P1: topic truncated in titles and queries | Instruction prefixes and suffixes are dropped instead of the end of the topic; demo queries are keywords | Manual runs |
| P1: title-only records quoted as evidence | Sources with no abstract or body text are skipped | Manual runs |
| P1: deep research rounds 2–3 added nothing | Each round gets its own source budget, so gap-analysis rounds can still add sources | Code review |
| P1: a wrong number counted only as "partly supported" | A figure the cited source doesn't contain is now **unsupported** | `test_claim_statuses` |
| P1: the demo's planted errors were not disclosed | Results page shows a banner explaining the demo model and its two planted errors; the Home KPI says so too | Browser smoke test |
| P1: Audience stayed "Teacher / examiner" in every mode | Default now follows the selected mode unless the user typed their own | Browser smoke test |
| P1: keys echoed back to the browser; keys file briefly world-readable | Key inputs show only a "key set" placeholder; `keys.json` is created with mode 0600 from the start | Code review |
| P1: in-app benchmark re-runs overwrote committed results | Re-runs write to `~/.verity/bench`, and the page labels each result as "live re-run" or "committed" | Code review |
| P1: Coach gave 8.7/10 to weak text and repeated the same suggestion | The demo coach no longer invents rubric scores (it reports measured "style fit" instead); each suggestion is specific to the issue; duplicate issues are removed; raw metric keys are replaced with readable names | Browser smoke test |
| P2: authors like "freelance journalist"; `&amp;`; "Mobility?." | Author-role filter, HTML-entity unescaping, punctuation-aware citation formatting | `test_clean_authors_drops_roles`, manual check |
| P2: same quote used in several sections | Drafting prefers sources not yet cited in earlier sections | 7 distinct sources, none used more than twice (previously 3–4 uses) |
| P2: comparison table clipped on mobile; disabled button looked enabled; pills cut off | Horizontal-scroll wrapper; muted dashed style for disabled buttons; pills wrap | 390 px smoke test |
| P2: citation checker showed an unrelated "closest record" for not-found references | Closest record is hidden when title similarity is below 0.6 | Code review |

## Still open

- The **Versions diff** and **authorship** views still render one flat block of text instead of per-paragraph diffs with headings.
- During a run, the compose form stays on screen and there is no cancel button.
- Relevance is lexical. A borderline paper can still get in, for example "Home Market Effect" for a work-from-home topic.
- End-to-end quality with real cloud or local LLMs has not been benchmarked. That was out of scope for this phase by design.
