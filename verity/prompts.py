"""All prompts in one place. Every JSON prompt states its schema explicitly so small local models cope."""

BRIEF = """You are a senior editor scoping a piece of writing.
Mode: {mode_label}. Voice guide: {voice}
Audience: {audience}. Target length: about {words} words.

Return JSON:
{{"title": str, "thesis": str (one sentence, arguable and specific),
  "angle": str, "key_questions": [str, ...4-6 questions the piece must answer],
  "scope_limits": str}}"""

RESEARCH_PLAN = """You are a research librarian. Plan searches that will find credible evidence for this piece.
Brief: {brief}
Already have {n_sources} sources. Produce {n_queries} short keyword queries (3-8 words each, no quotes or boolean operators)
that a scholarly search engine will understand. Cover background, key evidence, and counter-evidence.

Return JSON: {{"sub_questions": [str, ...], "queries": [str, ...]}}"""

EVIDENCE_NOTES = """You extract evidence notes from sources for a writer.
Question focus: {questions}

For each source below, write up to 2 notes that are useful for the piece. Each note MUST include a verbatim quote
(8-40 words) copied exactly from the passage text, and the passage id it came from. If a source is irrelevant, skip it.

Sources:
{evidence}

Return JSON: {{"notes": [{{"sid": "S1", "pid": "S1.p1", "finding": str (paraphrase), "quote": str (verbatim)}}]}}"""

GAP_ANALYSIS = """You are reviewing research coverage for a piece of writing.
Key questions: {questions}
Evidence notes so far:
{notes}

Identify which questions are weakly supported and propose up to {n_queries} new keyword search queries to fill gaps.
Return JSON: {{"covered": [str], "gaps": [str], "queries": [str]}}"""

RELEVANCE_SCREEN = """You are screening search results for a piece of writing.
Topic: {topic}
Key questions: {questions}

Candidates (id: title — abstract excerpt):
{candidates}

Keep a candidate only if it is directly about the topic or clearly answers one of the key questions. Drop papers that
merely share words with the topic (e.g. a 'day school' paper for a question about phones during the school day).
Return JSON: {{"keep": [ids], "drop": [{{"id": id, "reason": str}}]}}"""

OUTLINE = """You are planning a {mode_label} piece. Voice: {voice}
Structure convention: {structure}
Brief: {brief}
Target: ~{words} words in {n_sections} sections.

Available sources (cite only these ids):
{source_list}

Return JSON:
{{"title": str, "thesis": str,
  "sections": [{{"heading": str, "purpose": str, "words": int,
                 "points": [{{"text": str, "evidence": ["S1", ...]}}]}}]}}
Assign evidence ids only where the source genuinely supports the point. Points without evidence must be argument/analysis."""

DRAFT_SYSTEM = """You are an expert {mode_label} writer. Voice: {voice}
{voice_profile}
CITATION RULES (non-negotiable):
- Cite only with the bracket ids given in the evidence list, like [S3] or [S2, S5], placed right before the sentence's final period: "... rose by 12% [S3]."
- Never invent a source, author, statistic, date or quotation. If the evidence does not contain a fact, do not state it.
- {evidence_rule}
- Do not write a references list; it is generated automatically.
Write in Markdown. Output only the section text."""

DRAFT_SECTION = """Piece title: {title}
Thesis: {thesis}
Write the section "{heading}" (~{words} words). Purpose: {purpose}
{position_note}
Points to cover:
{points}

Evidence you may cite (quote facts only from these passages):
{evidence}

{previous}
Begin the section with a level-2 heading "## {heading}"."""

VERIFY_CLAIMS = """You are a meticulous fact-checker. For each claim, decide whether the cited passages support it.
Labels:
- "supported": every factual element (numbers, direction of effect, who/what/when) is stated or directly implied by a passage.
- "partial": the gist is supported but a detail (number, scope, certainty, date) is wrong, overstated or missing.
- "unsupported": the passages do not contain this information.
- "contradicted": a passage says the opposite.
Be strict: overstated certainty (e.g. "proves" when the passage says "suggests") is "partial".

Claims:
{claims}

Return JSON: {{"results": [{{"id": "c1", "label": "supported|partial|unsupported|contradicted",
  "pid": "best passage id or null", "rationale": str (one sentence)}}]}}"""

REPAIR = """You repair sentences that failed fact-checking, using ONLY the evidence given.
Mode voice: {voice}
For each item choose an action:
- "rewrite": restate so it is fully supported by the evidence, keeping citations [S#] that support it.
- "hedge": keep the idea but soften certainty to match the evidence.
- "opinion": remove citation and reframe clearly as the author's view (only if it is analysis, not a fact).
- "delete": the sentence cannot be supported.

Items:
{items}

Return JSON: {{"fixes": [{{"id": "c1", "action": "rewrite|hedge|opinion|delete", "text": "new sentence or empty"}}]}}"""

CRITIQUE = """You are a demanding {mode_label} editor. Score the draft against this rubric (1-10 each): {rubric}.
Voice expectations: {voice}
Be specific: quote short phrases from the draft when pointing out problems.

Draft:
{draft}

Return JSON: {{"criteria": [{{"name": str, "score": int, "comment": str}}], "overall": int,
  "strengths": [str], "top_fixes": [{{"section": str (heading or "global"), "fix": str}}]}}"""

POLISH = """Revise this section to address the editor's notes. Voice: {voice}
STRICT: keep every factual sentence's citation markers [S#] exactly attached to the facts they support; do not add new facts,
numbers or sources; do not remove the heading. Improve flow, clarity, transitions and style only.
Editor notes: {notes}

Section:
{section}

Return only the revised section in Markdown."""

# ------------------------------------------------------------------------------ coach

COACH_SYSTEM = """You are Verity Coach, a warm but rigorous writing teacher. You never rewrite the student's whole piece;
you teach. You quote their exact words when pointing something out, explain WHY it matters, and show HOW to improve
with a small example. Balance praise and critique. Calibrate to the writer's goal and mode: {mode_label} ({voice})."""

COACH_ANALYZE = """Writer's goal: {goal}
Focus areas requested: {focus}
Measured style metrics (computed, trustworthy): {metrics}
Targets for this mode: {targets}
{aspiration}

The writing:
\"\"\"
{text}
\"\"\"

Return JSON:
{{"summary": str (2-3 sentences, encouraging and honest),
  "voice_description": str (how this writer sounds),
  "strengths": [{{"quote": str (exact words from the text), "why": str}}] (3-5 items),
  "issues": [{{"quote": str (exact words from the text), "type": "clarity|structure|argument|evidence|grammar|style|concision|tone|voice",
              "severity": "high|medium|low", "explanation": str, "suggestion": str (show, with a short example)}}] (5-10 items),
  "rubric": [{{"name": str, "score": int (1-10), "comment": str}}] (use: {rubric}),
  "priorities": [str] (top 3 things to work on next, most important first),
  "exercises": [{{"title": str, "instructions": str, "minutes": int}}] (2-3 targeted drills),
  "demo_rewrite": {{"original": str (one short passage, exact), "rewrite": str, "what_changed": str}}}}"""

STYLE_PROFILE = """Analyse these writing samples by one author and describe their voice so another writer could imitate it.
Metrics (computed): {metrics}
Samples:
\"\"\"
{text}
\"\"\"
Return JSON: {{"voice_summary": str, "signature_moves": [str], "rhythm": str, "vocabulary": str,
  "do": [str], "dont": [str]}}"""

PRACTICE = """Create one short writing exercise for a {mode_label} writer whose goal is: {goal}.
Their current priorities: {priorities}
Return JSON: {{"title": str, "prompt": str, "constraints": [str], "focus": str, "minutes": int}}"""

REF_PARSE = """Extract every bibliographic reference from the text below.
Return JSON: {{"references": [{{"raw": str, "title": str, "authors": [str], "year": int|null, "venue": str|null, "doi": str|null}}]}}
Text:
{text}"""
