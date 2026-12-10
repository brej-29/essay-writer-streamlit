"""Exports: Markdown, DOCX, PDF, standalone HTML, trust report and a full evidence bundle (ZIP)."""
from __future__ import annotations

import html as _html
import io
import json
import re
import time
import zipfile
from typing import Any, Dict, List

from verity.provenance import ProvenanceLog, report_markdown, verify_chain


def _md_inline_to_html(s: str) -> str:
    s = _html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def md_to_blocks(md: str) -> List[tuple]:
    """Very small markdown → (kind, text) block list for DOCX/PDF/HTML."""
    blocks = []
    for para in re.split(r"\n\s*\n", md.strip()):
        p = para.strip()
        if not p:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", p)
        if m and "\n" not in p:
            blocks.append((f"h{len(m.group(1))}", m.group(2).strip()))
        elif all(re.match(r"^\s*[-*]\s+", l) for l in p.split("\n")):
            for l in p.split("\n"):
                blocks.append(("li", re.sub(r"^\s*[-*]\s+", "", l)))
        else:
            blocks.append(("p", " ".join(l.strip() for l in p.split("\n"))))
    return blocks


def to_docx(md: str, title: str = "") -> bytes:
    import docx
    from docx.shared import Pt
    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name = "Georgia"
    st.font.size = Pt(11.5)
    for kind, text in md_to_blocks(md):
        clean = re.sub(r"\*\*?(.+?)\*\*?", r"\1", text)
        clean = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", clean)
        if kind.startswith("h"):
            d.add_heading(clean, level=min(int(kind[1]) - 1, 4) if kind != "h1" else 0)
        elif kind == "li":
            d.add_paragraph(clean, style="List Bullet")
        else:
            d.add_paragraph(clean)
    d.core_properties.title = title or "Verity document"
    d.core_properties.comments = "Generated with Verity Studio — verified writing"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def to_pdf(md: str, title: str = "") -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm, topMargin=2 * cm,
                            bottomMargin=2 * cm, title=title or "Verity document")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Times-Roman", fontSize=11.5, leading=16, spaceAfter=8)
    h = {1: ParagraphStyle("h1", parent=ss["Title"], fontName="Times-Bold"),
         2: ParagraphStyle("h2", parent=ss["Heading2"], fontName="Times-Bold"),
         3: ParagraphStyle("h3", parent=ss["Heading3"], fontName="Times-Bold")}
    story = []
    for kind, text in md_to_blocks(md):
        t = _md_inline_to_html(text)
        if kind.startswith("h"):
            story.append(Paragraph(t, h.get(int(kind[1]), h[3])))
        elif kind == "li":
            story.append(Paragraph("• " + t, body))
        else:
            story.append(Paragraph(t, body))
        story.append(Spacer(1, 2))
    doc.build(story)
    return buf.getvalue()


def to_html(md: str, title: str = "", trust: Dict[str, Any] | None = None) -> str:
    parts = []
    for kind, text in md_to_blocks(md):
        t = _md_inline_to_html(text)
        if kind.startswith("h"):
            parts.append(f"<{kind}>{t}</{kind}>")
        elif kind == "li":
            parts.append(f"<li>{t}</li>")
        else:
            parts.append(f"<p>{t}</p>")
    badge = ""
    if trust:
        badge = (f"<div class='badge'>Verified with Verity · Trust {trust.get('score')}/100 (grade {trust.get('grade')}) · "
                 f"{sum(v for k, v in trust.get('counts', {}).items() if k != 'opinion')} claims checked</div>")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{_html.escape(title)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font-family:Georgia,'Times New Roman',serif;max-width:720px;margin:48px auto;padding:0 20px;line-height:1.7;color:#1f2937}}
h1{{font-size:2.1rem;line-height:1.2}}h2{{margin-top:2rem}}a{{color:#6d28d9}}
.badge{{font-family:system-ui,sans-serif;font-size:.8rem;background:#ede9fe;color:#5b21b6;padding:8px 12px;border-radius:999px;display:inline-block;margin-bottom:24px}}</style>
</head><body>{badge}{''.join(parts)}</body></html>"""


def trust_report_markdown(result: Dict[str, Any]) -> str:
    v = result.get("verification", {})
    lines = [f"# Trust report: {result.get('title', '')}", "",
             f"- Trust score: **{v.get('score')}/100** (grade **{v.get('grade')}**)",
             f"- Judge: {v.get('judge')}", f"- Writer: {result.get('models', {}).get('writer')}",
             f"- Sources in ledger: {len(result.get('sources', []))}; cited: {len(result.get('cited_order', []))}", "",
             "## Score history", ""]
    for h in result.get("verification_history", []):
        lines.append(f"- {h['stage']}: {h['score']} ({h['grade']}) — " + ", ".join(f"{k}: {n}" for k, n in h["counts"].items() if n))
    lines += ["", "## Claims", ""]
    for c in v.get("claims", []):
        if c["status"] == "opinion":
            continue
        lines.append(f"- **{c['status']}** · {c['sentence']}")
        if c.get("rationale"):
            lines.append(f"  - {c['rationale']}")
        if c.get("evidence"):
            lines.append(f"  - Evidence ({c.get('pid')}): \"{c['evidence'][:300]}\"")
    if v.get("source_flags"):
        lines += ["", "## Source flags", ""] + [f"- {f['message']}" for f in v["source_flags"]]
    return "\n".join(lines) + "\n"


def bundle_zip(result: Dict[str, Any]) -> bytes:
    title = result.get("title", "essay")
    final = result.get("rendered_markdown", "")
    prov = ProvenanceLog.from_dict(result.get("provenance", {}))
    final_plain = result.get("human_final") or result.get("final_markdown", "")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("essay.md", final)
        z.writestr("essay.html", to_html(final, title, result.get("verification")))
        try:
            z.writestr("essay.docx", to_docx(final, title))
            z.writestr("essay.pdf", to_pdf(final, title))
        except Exception as e:  # noqa: BLE001
            z.writestr("export_errors.txt", str(e))
        z.writestr("trust_report.md", trust_report_markdown(result))
        z.writestr("provenance.md", report_markdown(prov, final_plain, title))
        z.writestr("provenance.json", json.dumps(result.get("provenance", {}), indent=2))
        z.writestr("provenance_check.json", json.dumps(verify_chain(result.get("provenance", {}).get("events", [])), indent=2))
        z.writestr("sources.json", json.dumps(result.get("sources", []), indent=2))
        z.writestr("verification.json", json.dumps(result.get("verification", {}), indent=2))
        z.writestr("outline.json", json.dumps(result.get("outline", {}), indent=2))
        for i, d in enumerate(result.get("drafts", [])):
            z.writestr(f"versions/{i + 1:02d}_{re.sub(r'[^a-z0-9]+', '_', d['label'].lower())}.md", d["markdown"])
        z.writestr("run.json", json.dumps({k: v for k, v in result.items() if k not in ("drafts",)}, indent=2, default=str))
        z.writestr("README.txt", f"Verity evidence bundle\nCreated {time.ctime(result.get('created', time.time()))}\n"
                                 "essay.* — final text with bibliography\ntrust_report.md — every claim and its evidence\n"
                                 "provenance.* — tamper-evident authorship log (verify with verity.provenance.verify_chain)\n")
    return buf.getvalue()
