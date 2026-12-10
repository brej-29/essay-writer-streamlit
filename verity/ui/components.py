"""HTML builders and ECharts specs used across pages."""
from __future__ import annotations

import html
import re
import time
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Tuple

from verity.textutil import CITE_RE, cited_ids, split_sentences
from verity.verify.claims import STATUS_META

E = html.escape


def chips(items: Iterable[tuple]) -> str:
    return '<div class="v-chips">' + "".join(f'<span class="v-chip {c}">{E(t)}</span>' for t, c in items) + "</div>"


def hero(eyebrow: str, title_html: str, lead: str, chip_items: Iterable[tuple] = ()) -> str:
    return (f'<div class="v-hero"><div class="v-eyebrow">{E(eyebrow)}</div><h1>{title_html}</h1>'
            f'<p class="lead">{lead}</p>{chips(chip_items)}</div>')


def page_header(eyebrow: str, title: str, sub: str = "", right_html: str = "") -> str:
    return (f'<div style="display:flex;justify-content:space-between;align-items:flex-end;gap:18px;flex-wrap:wrap;margin-bottom:10px">'
            f'<div><div class="v-eyebrow">{E(eyebrow)}</div>'
            f'<div class="v-serif" style="font-size:2.5rem;font-weight:800;line-height:1.1;margin:.2rem 0"><span class="v-grad">{E(title)}</span></div>'
            f'<div class="v-muted" style="max-width:780px">{sub}</div></div><div>{right_html}</div></div>')


def feature_card(icon: str, title: str, body: str) -> str:
    return f'<div class="v-card"><div class="v-icon">{icon}</div><h3>{E(title)}</h3><p>{body}</p></div>'


def kpis(items: Iterable[tuple]) -> str:
    out = []
    for k, v, s in items:
        out.append(f'<div class="v-kpi"><div class="k">{E(k)}</div><div class="v">{v}</div><div class="s">{s}</div></div>')
    return '<div class="v-kpis">' + "".join(out) + "</div>"


def stepper(stages: List[str], labels: Dict[str, str], state: Dict[str, str], timings: Dict[str, Any]) -> str:
    out = ['<div class="v-stepper">']
    icons = {"done": "✓", "active": "•", "skipped": "–"}
    for i, s in enumerate(stages):
        st = state.get(s, "pending")
        t = timings.get(s)
        tlabel = f"{t:.1f}s" if isinstance(t, (int, float)) and st == "done" and t < 10000 else ""
        out.append(f'<div class="v-step {st}"><div class="dot">{icons.get(st, i + 1)}</div>'
                   f'<div class="lbl">{E(labels.get(s, s))}</div><div class="t">{tlabel}</div></div>')
    out.append("</div>")
    return "".join(out)


def feed(rows: List[Dict[str, Any]], limit: int = 80) -> str:
    out = ['<div class="v-feed">']
    for r in rows[-limit:][::-1]:
        tm = time.strftime("%H:%M:%S", time.localtime(r.get("ts", time.time())))
        out.append(f'<div class="row"><div class="ic">{r.get("icon", "•")}</div><div class="tx">{r.get("text", "")}</div>'
                   f'<div class="tm">{tm}</div></div>')
    out.append("</div>")
    return "".join(out)


# ------------------------------------------------------------------------------ essay

def _inline_md(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2" target="_blank">\1</a>', s)
    return s


def _tip(c: Dict[str, Any], sources: Dict[str, Dict[str, Any]]) -> str:
    meta = STATUS_META.get(c["status"], {"label": c["status"], "color": "#94a3b8"})
    src_lines = []
    for sid in c.get("cited", []):
        s = sources.get(sid)
        if s:
            src_lines.append(f"[{sid}] {E(s.get('title', '')[:110])} ({s.get('year') or 'n.d.'})")
        else:
            src_lines.append(f"[{sid}] — not in source list")
    q = f'<span class="q">“{E(c.get("evidence", "")[:420])}”</span>' if c.get("evidence") else ""
    rat = E(c.get("rationale", ""))
    return (f'<span class="tip"><span class="st" style="color:{meta["color"]}">{meta["label"]}</span>'
            f'{" · " + E(c.get("method", "")) if c.get("method") else ""}<br>{rat}{q}'
            f'<span class="src">{"<br>".join(src_lines)}</span></span>')


def annotated_essay(markdown: str, claims: List[Dict[str, Any]], sources: List[Dict[str, Any]],
                    show_highlights: bool = True, numbering: Optional[Dict[str, int]] = None) -> str:
    by_sentence = {c["sentence"]: c for c in claims}
    src_map = {s["sid"]: s for s in sources}
    order: Dict[str, int] = numbering or {}
    out = ['<div class="v-paper">']
    for para in re.split(r"\n\s*\n", markdown.strip()):
        p = para.strip()
        if not p:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", p)
        if m and "\n" not in p:
            lvl = min(len(m.group(1)), 3)
            out.append(f"<h{lvl}>{E(m.group(2))}</h{lvl}>")
            continue
        sents = split_sentences(p)
        frag = []
        for s in sents:
            def cite_repl(mm: re.Match) -> str:
                ids = [x.strip() for x in re.split(r"[,;]", mm.group(1))]
                labels = []
                for x in ids:
                    if x not in order and x in src_map:
                        order[x] = len(order) + 1
                    labels.append(str(order.get(x, "?")) if x in src_map else f"{x}?")
                return f'<sup class="cite">{",".join(labels)}</sup>'
            body = CITE_RE.sub(cite_repl, _inline_md(E(s)))
            c = by_sentence.get(s)
            if show_highlights and c and c["status"] != "opinion":
                frag.append(f'<span class="claim {c["status"]}">{body}{_tip(c, src_map)}</span>')
            else:
                frag.append(body)
        out.append("<p>" + " ".join(frag) + "</p>")
    if order:
        out.append('<div class="refs"><h2>Sources</h2>')
        for sid, n in sorted(order.items(), key=lambda x: x[1]):
            s = src_map.get(sid, {})
            link = f"https://doi.org/{s['doi']}" if s.get("doi") else s.get("url") or ""
            au = ", ".join(s.get("authors", [])[:3]) + (" et al." if len(s.get("authors", [])) > 3 else "")
            out.append(f'<p><b>{n}.</b> {E(au)}{". " if au else ""}({s.get("year") or "n.d."}). {E(s.get("title", ""))}. '
                       f'<i>{E(s.get("venue") or "")}</i>{(" <a href=" + chr(34) + E(link) + chr(34) + " target=_blank>" + E(link) + "</a>") if link else ""}</p>')
        out.append("</div>")
    out.append("</div>")
    return "".join(out)


def legend() -> str:
    items = [("supported", "#10b981"), ("partial", "#d97706"), ("unsupported", "#dc2626"), ("needs_citation", "#ea580c")]
    return '<div class="v-legend">' + "".join(
        f'<span><i style="background:{c}"></i>{STATUS_META[k]["label"]}</span>' for k, c in items) + \
        '<span class="v-muted">Hover any highlighted sentence to see its evidence.</span></div>'


def source_card(s: Dict[str, Any], cited_n: Optional[int] = None) -> str:
    cred = s.get("credibility", {}) or {}
    score = cred.get("score", 0)
    badges = []
    if s.get("registry_verified"):
        badges.append(("Registry-verified", "green"))
    if s.get("is_retracted"):
        badges.append(("RETRACTED", "red"))
    if s.get("kind"):
        badges.append((s["kind"].replace("-", " "), "gray"))
    if s.get("cited_by"):
        badges.append((f"cited by {s['cited_by']:,}", "cyan"))
    if cited_n:
        badges.append((f"cited as [{cited_n}]", "pink"))
    link = f"https://doi.org/{s['doi']}" if s.get("doi") else s.get("url")
    title = f'<a href="{E(link)}" target="_blank" style="color:#e6e8f2;text-decoration:none">{E(s.get("title", ""))}</a>' if link else E(s.get("title", ""))
    au = ", ".join(s.get("authors", [])[:3]) + (" et al." if len(s.get("authors", [])) > 3 else "")
    note = ""
    if s.get("notes"):
        note = f'<div class="quote">“{E(str(s["notes"][0].get("quote", ""))[:220])}”</div>'
    elif s.get("text"):
        note = f'<div class="quote">{E(s["text"][:200])}…</div>'
    return (f'<div class="v-src"><span class="sid">{E(s.get("sid", ""))}</span><h4>{title}</h4>'
            f'<div class="meta">{E(au) or "Unknown authors"} · {s.get("year") or "n.d."} · {E(s.get("venue") or s.get("origin", ""))}</div>'
            f'{chips(badges)}<div class="v-bar"><div style="width:{int(score * 100)}%"></div></div>'
            f'<div class="meta" title="{E("; ".join(cred.get("reasons", [])))}">Credibility {score:.2f} · {E(", ".join(cred.get("reasons", [])[:2]))}</div>{note}</div>')


def annotated_text(text: str, annotations: List[Dict[str, Any]]) -> str:
    out, pos = [], 0
    for a in sorted(annotations, key=lambda x: x["start"]):
        if a["start"] < pos:
            continue
        out.append(E(text[pos:a["start"]]))
        sev = "good" if a.get("severity") == "good" else a.get("severity", "low")
        kind = "Strength" if sev == "good" else f'{a.get("type", "").title()} · {a.get("severity", "")}'
        src = "coach" if a.get("source") == "coach" else "rule"
        out.append(f'<span class="an {sev}">{E(text[a["start"]:a["end"]])}<span class="tip"><b>{E(kind)}</b> '
                   f'<span class="v-muted">({src})</span><br>{E(str(a.get("message", "")))}</span></span>')
        pos = a["end"]
    out.append(E(text[pos:]))
    return '<div class="v-annot">' + "".join(out) + "</div>"


def flow(steps: List[Tuple[str, str, str]], loop_index: Optional[int] = None) -> str:
    """Horizontal pipeline of (icon, title, subtitle) cards; the loop step is highlighted."""
    parts = []
    for i, (icon, title, sub) in enumerate(steps):
        if i:
            parts.append('<div class="ar">→</div>')
        parts.append(f'<div class="st{" loop" if i == loop_index else ""}"><div class="n">{icon} STEP {i + 1}</div>'
                     f'<b>{E(title)}</b><span>{sub}</span></div>')
    return '<div class="v-flow">' + "".join(parts) + "</div>"


def _heading(par: str) -> Optional[Tuple[int, str]]:
    m = re.match(r"^(#{1,6})\s+(.*)$", par.strip())
    return (len(m.group(1)), m.group(2)) if m else None


def _block(par_html: str, raw: str, cls: str = "") -> str:
    h = _heading(raw)
    if h:
        return f'<div class="v-h v-h{min(h[0], 3)} {cls}">{par_html.lstrip("#").strip()}</div>'
    return f'<p class="{cls}">{par_html}</p>'


def authorship_html(spans: List[Dict[str, Any]], human_pct: float) -> str:
    meter = (f'<div class="v-meter"><div class="h" style="width:{human_pct}%"></div><div class="a" style="width:{100 - human_pct}%"></div></div>'
             f'<div class="v-legend" style="margin-top:8px"><span><i style="background:#34d399"></i>Written by you ({human_pct}%)</span>'
             f'<span><i style="background:#8b5cf6"></i>From AI output ({round(100 - human_pct, 1)}%)</span></div>')
    paras: Dict[int, List[Dict[str, Any]]] = {}
    for sp in spans[:4000]:
        paras.setdefault(int(sp.get("para", 0)), []).append(sp)
    blocks = []
    for _, sps in sorted(paras.items()):
        raw = " ".join(x["text"] for x in sps)
        h = _heading(raw)
        if h:  # headings are structure, not prose: show them plainly
            blocks.append(f'<div class="v-h v-h{min(h[0], 3)}">{E(h[1])}</div>')
            continue
        blocks.append("<p>" + " ".join(f'<span class="{x["who"]}">{E(x["text"])}</span>' for x in sps) + "</p>")
    return meter + f'<div class="v-auth">{"".join(blocks)}</div>'


def _paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]


def _word_diff(a: str, b: str) -> str:
    wa, wb = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(E(" ".join(wa[i1:i2])))
        if op in ("delete", "replace"):
            out.append(f"<del>{E(' '.join(wa[i1:i2]))}</del>")
        if op in ("insert", "replace"):
            out.append(f"<ins>{E(' '.join(wb[j1:j2]))}</ins>")
    return " ".join(out)


def diff_stats(a: str, b: str) -> Dict[str, int]:
    pa, pb = _paragraphs(a), _paragraphs(b)
    st = {"changed": 0, "added": 0, "removed": 0, "unchanged": 0}
    for op, i1, i2, j1, j2 in SequenceMatcher(None, pa, pb, autojunk=False).get_opcodes():
        if op == "equal":
            st["unchanged"] += i2 - i1
        elif op == "delete":
            st["removed"] += i2 - i1
        elif op == "insert":
            st["added"] += j2 - j1
        else:
            k = min(i2 - i1, j2 - j1)
            st["changed"] += k
            st["removed"] += (i2 - i1) - k
            st["added"] += (j2 - j1) - k
    return st


def diff_html(a: str, b: str, changed_only: bool = False) -> str:
    """Paragraph-aligned diff: unchanged paragraphs render plainly (or collapse), changed ones get a word diff,
    headings stay headings. Short texts with no paragraph breaks fall back to a single word diff."""
    pa, pb = _paragraphs(a), _paragraphs(b)
    if len(pa) <= 1 and len(pb) <= 1:
        return f'<div class="v-diff"><p>{_word_diff(a, b)}</p></div>'
    out: List[str] = []
    skipped = 0

    def flush():
        nonlocal skipped
        if skipped:
            out.append(f'<div class="v-skip">⋯ {skipped} unchanged paragraph{"s" if skipped > 1 else ""}</div>')
            skipped = 0

    for op, i1, i2, j1, j2 in SequenceMatcher(None, pa, pb, autojunk=False).get_opcodes():
        if op == "equal":
            for par in pa[i1:i2]:
                if changed_only and not _heading(par):
                    skipped += 1
                    continue
                flush()
                out.append(_block(E(par), par, "same"))
            continue
        flush()
        olds, news = pa[i1:i2], pb[j1:j2]
        k = min(len(olds), len(news)) if op == "replace" else 0
        for x, y in zip(olds[:k], news[:k]):
            out.append(_block(_word_diff(x, y), y, "chg"))
        for x in olds[k:]:
            out.append(_block(f"<del>{E(x)}</del>", x, "rm"))
        for y in news[k:]:
            out.append(_block(f"<ins>{E(y)}</ins>", y, "add"))
    flush()
    return '<div class="v-diff">' + "".join(out) + "</div>"


# ------------------------------------------------------------------------------ ECharts specs

def gauge(score: float, grade: str, title: str = "Trust score") -> Dict[str, Any]:
    return {
        "series": [{
            "type": "gauge", "startAngle": 210, "endAngle": -30, "min": 0, "max": 100, "radius": "95%",
            "progress": {"show": True, "width": 16, "roundCap": True,
                         "itemStyle": {"color": {"type": "linear", "x": 0, "y": 0, "x2": 1, "y2": 0,
                                                 "colorStops": [{"offset": 0, "color": "#8b5cf6"}, {"offset": 0.6, "color": "#22d3ee"},
                                                                {"offset": 1, "color": "#34d399"}]}}},
            "axisLine": {"roundCap": True, "lineStyle": {"width": 16, "color": [[1, "rgba(139,92,246,0.14)"]]}},
            "pointer": {"show": False}, "axisTick": {"show": False}, "splitLine": {"show": False}, "axisLabel": {"show": False},
            "anchor": {"show": False}, "title": {"show": True, "offsetCenter": [0, "36%"], "color": "#9aa0bd", "fontSize": 13},
            "detail": {"valueAnimation": True, "offsetCenter": [0, "-4%"], "fontSize": 46, "fontWeight": 800, "color": "#e6e8f2",
                       "formatter": "N/A" if grade == "N/A" else "{value}"},
            "data": [{"value": round(score, 1), "name": "No verifiable claims" if grade == "N/A" else f"{title} · grade {grade}"}],
        }]}


def donut(counts: Dict[str, int]) -> Dict[str, Any]:
    data = [{"value": v, "name": STATUS_META[k]["label"], "itemStyle": {"color": STATUS_META[k]["color"]}}
            for k, v in counts.items() if v and k in STATUS_META]
    return {"tooltip": {"trigger": "item"}, "legend": {"bottom": 0, "textStyle": {"color": "#c9cce0"}},
            "series": [{"type": "pie", "radius": ["48%", "74%"], "center": ["50%", "44%"], "avoidLabelOverlap": True,
                        "itemStyle": {"borderRadius": 8, "borderColor": "#0a0c16", "borderWidth": 3},
                        "label": {"show": False}, "data": data}]}


def history_line(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"tooltip": {"trigger": "axis"}, "grid": {"left": 40, "right": 20, "top": 30, "bottom": 30},
            "xAxis": {"type": "category", "data": [h["stage"] for h in history], "axisLabel": {"color": "#9aa0bd"}},
            "yAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"color": "#9aa0bd"},
                      "splitLine": {"lineStyle": {"color": "rgba(139,92,246,0.12)"}}},
            "series": [{"type": "line", "smooth": True, "symbolSize": 12, "data": [h["score"] for h in history],
                        "lineStyle": {"width": 4, "color": "#22d3ee"}, "itemStyle": {"color": "#8b5cf6"},
                        "label": {"show": True, "color": "#e6e8f2", "fontWeight": "bold"},
                        "areaStyle": {"color": {"type": "linear", "x": 0, "y": 0, "x2": 0, "y2": 1,
                                                "colorStops": [{"offset": 0, "color": "rgba(34,211,238,0.35)"},
                                                               {"offset": 1, "color": "rgba(34,211,238,0)"}]}}}]}


def radar(indicators: List[Dict[str, Any]], series: List[Dict[str, Any]]) -> Dict[str, Any]:
    colors = ["#22d3ee", "#8b5cf6", "#f472b6"]
    return {"tooltip": {}, "legend": {"bottom": 0, "textStyle": {"color": "#c9cce0"}},
            "radar": {"indicator": indicators, "radius": "66%", "splitNumber": 4,
                      "axisName": {"color": "#c9cce0", "fontSize": 11},
                      "splitLine": {"lineStyle": {"color": "rgba(139,92,246,0.25)"}},
                      "splitArea": {"areaStyle": {"color": ["rgba(139,92,246,0.04)", "rgba(139,92,246,0.08)"]}},
                      "axisLine": {"lineStyle": {"color": "rgba(139,92,246,0.25)"}}},
            "series": [{"type": "radar", "data": [
                {"value": s["value"], "name": s["name"], "symbolSize": 6,
                 "lineStyle": {"width": 2, "color": colors[i % 3], "type": "dashed" if s.get("dashed") else "solid"},
                 "itemStyle": {"color": colors[i % 3]},
                 "areaStyle": {"color": colors[i % 3], "opacity": 0.0 if s.get("dashed") else 0.18}} for i, s in enumerate(series)]}]}


def hbar(names: List[str], values: List[float], max_v: float = 10) -> Dict[str, Any]:
    return {"grid": {"left": 170, "right": 40, "top": 10, "bottom": 20},
            "xAxis": {"type": "value", "max": max_v, "axisLabel": {"color": "#9aa0bd"}, "splitLine": {"lineStyle": {"color": "rgba(139,92,246,0.1)"}}},
            "yAxis": {"type": "category", "data": names[::-1], "axisLabel": {"color": "#c9cce0"}},
            "series": [{"type": "bar", "data": values[::-1], "barWidth": 14, "label": {"show": True, "position": "right", "color": "#e6e8f2"},
                        "itemStyle": {"borderRadius": 8, "color": {"type": "linear", "x": 0, "y": 0, "x2": 1, "y2": 0,
                                                                   "colorStops": [{"offset": 0, "color": "#8b5cf6"}, {"offset": 1, "color": "#22d3ee"}]}}}]}


def ring(value: float, max_v: float, label: str) -> Dict[str, Any]:
    return {"series": [{"type": "gauge", "startAngle": 90, "endAngle": -270, "min": 0, "max": max_v, "radius": "92%",
                        "pointer": {"show": False},
                        "progress": {"show": True, "overlap": False, "roundCap": True, "clip": False, "width": 14,
                                     "itemStyle": {"color": "#f472b6"}},
                        "axisLine": {"lineStyle": {"width": 14, "color": [[1, "rgba(244,114,182,0.14)"]]}},
                        "splitLine": {"show": False}, "axisTick": {"show": False}, "axisLabel": {"show": False},
                        "title": {"offsetCenter": [0, "30%"], "color": "#9aa0bd", "fontSize": 12},
                        "detail": {"offsetCenter": [0, "-8%"], "fontSize": 36, "fontWeight": 800, "color": "#e6e8f2", "formatter": "{value}"},
                        "data": [{"value": value, "name": label}]}]}
