"""Writing modes. Each mode changes voice, structure, evidence rules, rubric and coaching targets."""
from __future__ import annotations

from typing import Dict, List

MODES: Dict[str, Dict] = {
    "student": {
        "label": "Student", "icon": "🎓", "color": "#60a5fa",
        "tagline": "Clear thesis, evidence per paragraph, honest about AI help.",
        "voice": ("Clear, formal-but-readable academic voice for a high-school or undergraduate reader. "
                  "Explicit thesis in the introduction, one main idea per body paragraph with topic sentences, "
                  "evidence followed by analysis, and a conclusion that synthesises rather than repeats."),
        "structure": "Introduction with thesis → body paragraphs (claim, evidence, analysis, link) → conclusion",
        "evidence_rule": "strict",
        "citation_style": "APA",
        "backends": ["openalex", "crossref"],
        "rubric": ["Thesis & focus", "Use of evidence", "Analysis", "Organization", "Clarity & mechanics", "Citation integrity"],
        "targets": {"avg_sentence_len": (15, 24), "flesch": (40, 65), "passive_pct": (0, 15), "first_person_pct": (0, 1.5),
                    "hedge_rate": (0.3, 2.0), "lexical_diversity": (0.45, 0.75), "avg_paragraph_sents": (4, 8)},
        "integrity_note": ("Student mode keeps a provenance record of what the AI wrote and what you wrote. "
                           "Check your institution's AI policy; the Coach tab helps you write it yourself."),
    },
    "academic": {
        "label": "Academic", "icon": "🔬", "color": "#a78bfa",
        "tagline": "Scholarly sources only, hedged claims, every assertion grounded.",
        "voice": ("Precise scholarly register. Define terms, situate claims in the literature, use calibrated "
                  "hedging (\"suggests\", \"is associated with\") proportional to the evidence, acknowledge limitations "
                  "and counter-evidence. No rhetorical flourish; no claim without a citation."),
        "structure": "Abstract-style opening → background/literature → argument sections → limitations → conclusion",
        "evidence_rule": "strict",
        "citation_style": "APA",
        "backends": ["openalex", "crossref", "arxiv"],
        "rubric": ["Contribution & argument", "Engagement with literature", "Precision of claims", "Methodological awareness", "Structure", "Citation integrity"],
        "targets": {"avg_sentence_len": (20, 30), "flesch": (20, 45), "passive_pct": (5, 30), "first_person_pct": (0, 1.0),
                    "hedge_rate": (0.8, 3.0), "lexical_diversity": (0.5, 0.8), "avg_paragraph_sents": (4, 9)},
        "integrity_note": "Academic mode refuses to cite anything that is not in the verified source ledger.",
    },
    "blog": {
        "label": "Blog / Creator", "icon": "✨", "color": "#f472b6",
        "tagline": "A hook, a voice, skimmable structure, facts that hold up.",
        "voice": ("Conversational, vivid and direct. Open with a hook (story, surprising fact or question), "
                  "speak to the reader as 'you', short paragraphs, descriptive subheadings, concrete examples, "
                  "and a takeaway or call to action. Facts and numbers must still be sourced."),
        "structure": "Hook → why it matters → 3-5 skimmable sections with subheadings → takeaway / CTA",
        "evidence_rule": "standard",
        "citation_style": "Inline links",
        "backends": ["openalex", "crossref", "wikipedia"],
        "rubric": ["Hook & title", "Voice & engagement", "Skimmability", "Usefulness", "Accuracy of facts", "Takeaway"],
        "targets": {"avg_sentence_len": (10, 18), "flesch": (55, 80), "passive_pct": (0, 10), "first_person_pct": (0.5, 5),
                    "hedge_rate": (0, 1.2), "lexical_diversity": (0.45, 0.75), "avg_paragraph_sents": (1, 4)},
        "integrity_note": "Every statistic in a post is checked against a source before you publish it.",
    },
    "general": {
        "label": "General", "icon": "🖋️", "color": "#34d399",
        "tagline": "Balanced, readable prose for any reader.",
        "voice": ("Clear, engaging and balanced prose for an intelligent general reader. Plain language, "
                  "smooth transitions, specific examples, and sources for factual claims."),
        "structure": "Introduction → developed sections → conclusion",
        "evidence_rule": "standard",
        "citation_style": "APA",
        "backends": ["openalex", "crossref"],
        "rubric": ["Clarity", "Structure", "Support", "Style", "Accuracy"],
        "targets": {"avg_sentence_len": (13, 22), "flesch": (45, 70), "passive_pct": (0, 15), "first_person_pct": (0, 3),
                    "hedge_rate": (0.2, 1.8), "lexical_diversity": (0.45, 0.75), "avg_paragraph_sents": (3, 7)},
        "integrity_note": "",
    },
}

EVIDENCE_RULES = {
    "strict": "Every sentence that states a fact, statistic, finding or another person's idea MUST end with a citation to the source list. Opinion and analysis sentences must be clearly framed as the author's reasoning.",
    "standard": "Cite a source for every statistic, study finding, date-bound fact or quotation. General knowledge and the author's own argument need no citation.",
    "light": "Cite sources for statistics and direct claims about research; keep citations unobtrusive.",
}

CITATION_STYLES: List[str] = ["APA", "MLA", "Chicago", "Harvard", "IEEE", "Inline links"]

LENGTHS = {"Short (~600 words)": 600, "Standard (~1000 words)": 1000, "Long (~1600 words)": 1600,
           "Extended (~2500 words)": 2500}

RESEARCH_DEPTHS = {
    "off": {"label": "Off", "rounds": 0, "queries": 0, "per_query": 0,
            "desc": "No retrieval. Uses only sources you provide; uncited factual claims get flagged."},
    "quick": {"label": "Quick", "rounds": 1, "queries": 4, "per_query": 4,
              "desc": "One round of focused searches across your chosen sources."},
    "deep": {"label": "Deep", "rounds": 3, "queries": 5, "per_query": 5,
             "desc": "Iterative: plan sub-questions → search → read → find gaps → search again (3 rounds)."},
}


def mode(key: str) -> Dict:
    return MODES.get(key, MODES["general"])
