"""Offline tests for the deterministic core (no network, no model)."""
import json

import pytest

from verity.citations import final_markdown, render_citations
from verity.coach.stylometry import lint, metrics, target_fit
from verity.jsonutil import extract_json
from verity.llm import LLM, ModelRouter, ProviderConfig
from verity.pipeline import Pipeline, WriteConfig
from verity.provenance import ProvenanceLog, authorship, verify_chain
from verity.research.sources import Ledger, Source
from verity.textutil import cited_ids, numbers_in, split_sentences
from verity.verify.claims import polarity_conflict, verify_essay
from verity.verify.references import parse_reference, split_references

PASSAGE = ("Students who took practice tests recalled 61% of the material after one week, compared with 40% "
           "for students who restudied the text.")


@pytest.fixture()
def ledger():
    lg = Ledger()
    lg.add(Source(title="Retrieval practice study", text=PASSAGE, authors=["Henry Roediger", "Jeffrey Karpicke"], year=2006,
                  venue="Psychological Science", doi="10.1111/j.1467-9280.2006.01693.x", kind="journal-article",
                  registry_verified=True))
    lg.add(Source(title="Unrelated", text="Coral reefs lost half their cover during marine heatwaves.", year=2018))
    lg.build_passages()
    return lg


# ----------------------------------------------------------------------------- text utils
def test_split_sentences_keeps_citations_and_abbreviations():
    s = split_sentences("Smith et al. found a rise of 12% [S1]. However, e.g. this varies. A new point.")
    assert s[0].endswith("[S1].")
    assert len(s) == 3


def test_cited_ids_and_numbers():
    assert cited_ids("x [S1, S3] y [S2]") == ["S1", "S3", "S2"]
    assert "61%" in numbers_in("recalled 61% of material [S12]")
    assert "12" not in numbers_in("as shown [S12]")


def test_extract_json_tolerant():
    assert extract_json('Sure! ```json\n{"a": 1,}\n```') == {"a": 1}
    assert extract_json("<think>hmm</think> [1, 2]") == [1, 2]
    assert extract_json("no json here") is None


# ----------------------------------------------------------------------------- verification
@pytest.mark.parametrize("sentence,expected", [
    ("Students who took practice tests recalled 61% of the material after one week, versus 40% for those who restudied [S1].", "supported"),
    ("Students who took practice tests recalled 75% of the material after one week, versus 40% for those who restudied [S1].", "unsupported"),
    ("Students who took practice tests recalled 61% of the material after one week, versus 40% for those who restudied [S2].", "unsupported"),
    ("Students who took practice tests recalled 61% of the material after one week [S9].", "fabricated_citation"),
    ("A recent study found that 61% of students remember more after testing.", "needs_citation"),
    ("Students who took practice tests recalled 40% of the material after one week, versus 61% for those who restudied [S1].", "contradicted"),
])
def test_claim_statuses(ledger, sentence, expected):
    rep = verify_essay(f"## T\n\n{sentence}", ledger, judge=None)
    assert rep.claims[0].status == expected, rep.claims[0].rationale


def test_opinion_not_penalised(ledger):
    rep = verify_essay("## T\n\nThis matters because it changes how we teach.", ledger, judge=None)
    assert rep.claims[0].status == "opinion"
    assert rep.grade == "N/A"  # nothing verifiable: no free A grade


def test_opinion_does_not_lower_score(ledger):
    rep = verify_essay("## T\n\nThis matters because it changes how we teach. Practice testing improved recall [S1].", ledger, judge=None)
    assert rep.grade != "N/A" and [c.status for c in rep.claims][0] == "opinion"


def test_polarity_uses_best_aligned_sentence():
    from verity.verify.claims import best_aligned_sentence
    abstract = ("Home working led to a 13% performance increase. Attrition fell by 50%. "
                "Performance was lower for some workers who chose to return to the office.")
    best = best_aligned_sentence("Home working led to a 13% performance decrease", [abstract])
    assert best.startswith("Home working led") and polarity_conflict("Home working led to a 13% performance decrease", best)


def test_superlative_causal_claims_need_citation(ledger):
    rep = verify_essay("## T\n\nMicroplastics are clearly the leading cause of cancer worldwide.", ledger, judge=None)
    assert rep.claims[0].status == "needs_citation"


def test_polarity_conflict():
    assert polarity_conflict("Scores were lower in the group", "Scores were higher in the group")
    assert polarity_conflict("Scores were higher in the group", "Scores were higher in the group") is None


# ----------------------------------------------------------------------------- citations
def test_render_apa_and_ieee(ledger):
    md = "Testing helps memory [S1]. Another [S1, S2]."
    apa, order = render_citations(md, ledger, "APA")
    assert "(Roediger & Karpicke, 2006)" in apa and order == ["S1", "S2"]
    ieee, _ = render_citations(md, ledger, "IEEE")
    assert "[1]" in ieee and "[1, 2]" in ieee
    full, _ = final_markdown(md, ledger, "MLA")
    assert "## Works Cited" in full


# ----------------------------------------------------------------------------- provenance
def test_provenance_chain_and_tamper_detection():
    log = ProvenanceLog()
    log.add("human", "brief", "topic")
    log.add("ai", "draft", "the quick brown fox jumps over the lazy dog")
    log.add("human", "edit", "the quick brown fox naps")
    d = log.to_dict()
    assert verify_chain(d["events"])["valid"]
    d["events"][1]["detail"]["model"] = "tampered"
    assert not verify_chain(d["events"])["valid"]


def test_authorship_attribution():
    a = authorship("the quick brown fox wrote this entirely new ending today", ["the quick brown fox jumps over"])
    assert a["ai_words"] == 4 and a["human_words"] == 6


# ----------------------------------------------------------------------------- references
def test_reference_parsing():
    txt = ("References\n\nLeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521, 436-444. "
           "https://doi.org/10.1038/nature14539\n\nHe, K. (2016). Deep residual learning for image recognition. 2016 IEEE CVPR, 770-778.")
    refs = [parse_reference(r) for r in split_references(txt)]
    assert len(refs) == 2
    assert refs[0].doi == "10.1038/nature14539" and refs[0].year == 2015 and refs[0].title == "Deep learning"
    assert refs[1].title == "Deep residual learning for image recognition"


# ----------------------------------------------------------------------------- coach
def test_metrics_and_lint():
    text = "In today's society, it is very important to note that the essay was written by me. " * 3
    m = metrics(text)
    assert m["sentences"] == 3 and m["passive_pct"] > 0
    kinds = {i["type"] for i in lint(text)}
    assert "style" in kinds
    fit = target_fit(m, {"avg_sentence_len": (15, 24)})
    assert fit["avg_sentence_len"]["status"] in ("on_target", "low", "high")


# ----------------------------------------------------------------------------- end-to-end (offline)
def test_pipeline_end_to_end_offline_catches_planted_errors():
    def fake_search(q, n):
        return [Source(title=f"Study on {q}", text=PASSAGE + " The effect held across age groups and subjects.",
                       authors=["A. Author"], year=2020, kind="journal-article", registry_verified=True, doi=f"10.1/{abs(hash(q)) % 999}")]
    router = ModelRouter(configs={"writer": ProviderConfig()})
    cfg = WriteConfig(topic="Does retrieval practice improve learning?", mode="student", research_depth="quick",
                      backends=["fake"], words=600)
    pipe = Pipeline(cfg, router, search_fns={"fake": fake_search})
    res = pipe.run_sync()
    hist = res["verification_history"]
    first = hist[0]["counts"]
    assert first["needs_citation"] + first["unsupported"] + first["partial"] >= 2  # planted errors detected
    assert res["verification"]["score"] >= hist[0]["score"]
    assert res["verification"]["counts"]["fabricated_citation"] == 0
    assert verify_chain(res["provenance"]["events"])["valid"]
    assert res["rendered_markdown"].count("## References") == 1
    json.dumps(res, default=str)  # serialisable for storage


def test_llm_param_fallback_is_model_agnostic():
    llm = LLM(ProviderConfig(provider="demo"))
    assert llm.ping()["ok"]
    assert llm.list_models() == ["verity-demo"]


def test_stemming_and_topic_coverage_ranking():
    from verity.research.engine import ResearchEngine, core_topic
    from verity.research.sources import Source
    from verity.textutil import stem
    assert stem("smartphones") == stem("smartphone") and stem("studies") == "study"
    assert core_topic("Argumentative essay: Should schools ban smartphones? Take a position.") == "Should schools ban smartphones?"
    eng = ResearchEngine(llm=None, backends=[], depth="quick", emit=lambda *a, **k: None)
    off = Source(title="Beyond the Community: Jewish Day School Education in Britain", text="This chapter examines Jewish day schools in Britain " * 5)
    on = Source(title="Smartphone bans in schools: effects on learning", text="We study a school smartphone ban and its effect on pupils " * 5)
    ranked = eng._rank([off, on], "should schools ban smartphones during the school day", core_topic("Should schools ban smartphones during the school day?"))
    assert ranked[0] is on and off.coverage < 0.45 <= on.coverage


def test_clean_authors_drops_roles():
    from verity.research.sources import clean_authors
    assert clean_authors(["Chris Stokel-Walker", "freelance journalist", "", "Jane Doe", "Jane Doe", "Editors"]) == ["Chris Stokel-Walker", "Jane Doe"]


def test_pipeline_cancel_stops_run():
    from verity.llm import ModelRouter, ProviderConfig
    from verity.pipeline import Pipeline, WriteConfig
    p = Pipeline(WriteConfig(topic="Tea and health", research_depth="off"), ModelRouter(configs={"writer": ProviderConfig()}))
    types = []
    for ev in p.stream():
        types.append(ev["type"])
        if ev["type"] == "token":
            p.cancel()
    assert types[-1] == "cancelled" and "done" not in types and not p.result


def test_research_env_is_per_context_and_reaches_threads():
    from concurrent.futures import ThreadPoolExecutor
    from verity.research import backends as B
    with B.using_env({"TAVILY_API_KEY": "session-a"}):
        with ThreadPoolExecutor(1) as ex:
            assert B.submit_ctx(ex, B.env, "TAVILY_API_KEY").result() == "session-a"
    assert B.env("TAVILY_API_KEY") in (None, __import__("os").environ.get("TAVILY_API_KEY"))


def test_relevance_screen_uses_model_and_guards_against_rejecting_all():
    from verity.research.engine import ResearchEngine
    from verity.research.sources import Source

    class FakeLLM:
        def __init__(self, keep):
            self.keep = keep

        def complete_json(self, *a, **k):
            return {"keep": self.keep}

    cands = [Source(title=f"Paper {i}", text="x " * 50) for i in range(4)]
    eng = ResearchEngine(llm=FakeLLM([0, 2, 3]), backends=[], depth="quick", emit=lambda *a, **k: None)
    assert [c.title for c in eng._screen(cands, "t", [], 10)] == ["Paper 0", "Paper 2", "Paper 3"]
    eng.llm = FakeLLM([])  # rejecting everything is ignored
    assert len(eng._screen(cands, "t", [], 10)) == 4
    eng.llm = FakeLLM("nonsense")
    assert len(eng._screen(cands, "t", [], 10)) == 4


def test_quote_check_verbatim_and_misquote():
    from verity.verify.claims import quote_check
    src = ["Retrieval practice, or the active recall of information from memory, is a highly effective learning strategy."]
    assert quote_check("As Serra notes, “the active recall of information from memory, is a highly effective” [S1].", src) == (True, "")
    ok, q = quote_check("As Serra notes, “the active recall of information from memory is a rarely effective strategy” [S1].", src)
    assert ok is False and "rarely" in q
    assert quote_check("No quotation here [S1].", src) is None


def test_e2e_bench_runs_offline(tmp_path):
    from bench.run_e2e_bench import main
    out = main(["--provider", "demo", "--research", "off", "--limit", "2", "--out-dir", str(tmp_path)])
    assert out["summary"]["runs_ok"] == 2 and (tmp_path / "results_e2e_demo-verity-demo.json").exists()


def test_env_key_not_sent_to_overridden_base_url(monkeypatch):
    from verity.llm import ProviderConfig
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    assert ProviderConfig(provider="openai", model="m").resolved_key() == "sk-env"
    assert ProviderConfig(provider="openai", model="m", base_url="https://api.openai.com/v1/").resolved_key() == "sk-env"
    assert ProviderConfig(provider="openai", model="m", base_url="https://evil.example/v1").resolved_key() is None
    assert ProviderConfig(provider="openai", model="m", base_url="https://evil.example/v1", api_key="typed").resolved_key() == "typed"


def test_edit_must_not_trade_a_broken_claim_for_a_higher_score():
    from verity.pipeline import not_worse
    from verity.verify.claims import VerificationReport

    def rep(score, **counts):
        return VerificationReport(claims=[], score=score, grade="B", counts=counts, source_flags=[], judge="t")
    before = rep(70.0, supported=5, partial=4, unsupported=1)
    assert not not_worse(rep(80.0, supported=8, unsupported=2), before)  # seen with a real model
    assert not_worse(rep(80.0, supported=7, partial=2, unsupported=1), before)
    assert not not_worse(rep(60.0, supported=5, partial=5), before)


def _mangle(v, how):
    """Shapes real models return instead of what the prompt asked for."""
    if how == "wrapped":
        return [v]
    if how == "prose":
        return "nonsense"
    if not isinstance(v, dict):
        return v
    f = {"null": lambda x: None, "scalar": lambda x: "plain text", "object": lambda x: {"a": "b"},
         "strings": lambda x: ["a b c"] if isinstance(x, list) else x,
         "objects": lambda x: [{"question": "why does it work"}] if isinstance(x, list) else x}[how]
    return {k: f(x) for k, x in v.items()}


@pytest.mark.parametrize("how", ["wrapped", "prose", "null", "scalar", "object", "strings", "objects"])
def test_malformed_model_json_never_aborts_a_run(how, monkeypatch):
    from verity.coach.coach import analyze, practice, style_profile
    monkeypatch.setattr("verity.llm.time.sleep", lambda s: None)  # skip the demo model's typing effect
    real = LLM._complete_json
    target = {}
    monkeypatch.setattr(LLM, "_complete_json", lambda self, *a, purpose="", **k: (
        _mangle(real(self, *a, purpose=purpose, **k), how) if purpose == target["p"] else real(self, *a, purpose=purpose, **k)))

    def search(q, n):
        return [Source(title=f"Retrieval practice and learning {i} {q}", text=PASSAGE * 2, authors=["A. Author"], year=2020,
                       kind="journal-article", registry_verified=True, doi=f"10.1/{i}{len(q)}") for i in range(4)]
    for p in ("brief", "research:plan", "research:screen", "research:notes", "research:gaps", "outline",
              "verify:claims", "repair", "critique"):
        target["p"] = p
        errors = []
        cfg = WriteConfig(topic="Does retrieval practice improve learning?", mode="student", research_depth="deep",
                          backends=["fake"], words=350)
        res = Pipeline(cfg, ModelRouter(configs={"writer": ProviderConfig()}), search_fns={"fake": search},
                       on_event=lambda e: errors.append(e.get("trace") or e["message"]) if e["type"] == "error" else None).run_sync()
        assert res and not errors, (p, errors)
    llm, text = LLM(ProviderConfig()), "Homework helps some students learn. However, results in primary school are mixed and often small. " * 4
    for p, run in (("coach:analyze", lambda: analyze(text, "", "student", llm, [])),
                   ("coach:practice", lambda: practice("student", "", [], llm)),
                   ("coach:profile", lambda: style_profile([text], llm))):
        target["p"] = p
        assert isinstance(run(), dict)
