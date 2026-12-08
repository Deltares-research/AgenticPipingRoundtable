"""Render a roundtable report's trace as a self-contained HTML timeline."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Mapping

import markdown

COLOURS = {
    "Case": "#6b7280",
    "Director": "#0f172a",
    "Experimental": "#d97706",
    "Physics": "#2563eb",
    "Modelling": "#059669",
    "Synthesis": "#7c3aed",
}
KIND_ICONS = {
    "case": "📄",
    "calculation": "🧮",
    "retrieval": "🔎",
    "lab_match": "🧪",
    "prompt": "📤",
    "response": "💬",
    "director": "🎙️",
    "reply": "💬",
    "distribution": "📊",
}
LONG_KINDS = {"response", "reply", "director"}


def _item(item: Any) -> str:
    head, _, rest = str(item).partition("\n")
    if not rest:
        return f"<li>{html.escape(head)}</li>"
    return (
        f"<li>{html.escape(head)}<details><summary>retrieved text</summary>"
        f'<pre class="chunk">{html.escape(rest)}</pre></details></li>'
    )


def _step(index: int, event: Mapping[str, Any]) -> str:
    colour = COLOURS.get(event["actor"], "#374151")
    kind = event["kind"]
    body = ""
    if event.get("items"):
        body += "<ul>" + "".join(_item(i) for i in event["items"]) + "</ul>"
    if event.get("detail"):
        if kind in LONG_KINDS:
            body += f'<div class="md">{markdown.markdown(event["detail"], extensions=["tables", "fenced_code"])}</div>'
        else:
            body += f"<pre>{html.escape(event['detail'])}</pre>"
    open_attr = " open" if kind in LONG_KINDS else ""
    details = f"<details{open_attr}><summary>details</summary>{body}</details>" if body else ""
    side = " director" if kind == "director" else (" reply" if kind == "reply" else "")
    return (
        f'<div class="step{side}" style="--c:{colour}">'
        f'<div class="time">{event["t"]:.1f}s<br><small>#{index}</small></div>'
        f'<div class="card"><div class="head"><span class="actor">{html.escape(event["actor"])}</span> '
        f'{KIND_ICONS.get(kind, "•")} <span class="kind">{html.escape(kind)}</span></div>'
        f'<div class="title">{html.escape(event["title"])}</div>{details}</div></div>'
    )


def _summary(report: Mapping[str, Any]) -> str:
    out = ""
    for d in report.get("distributions") or []:
        rows = "".join(
            f"<tr><td>{html.escape(f['aspect'])}</td><td>{html.escape(f['category'])}</td>"
            f"<td>{'yes' if f['scale_dependent'] else 'no'}</td>"
            f"<td>{f['p5']:.2f} / {f['p50']:.2f} / {f['p95']:.2f}</td>"
            f"<td>{html.escape(', '.join(f['source_agents']))}</td>"
            f"<td>{html.escape(f['rationale'])}</td></tr>"
            for f in d["factors"]
        )
        joint = ""
        if d.get("joint_p50") is not None:
            joint = (
                f"<p><b>Director joint judgment</b> (accounts for dependence between factors; headline): "
                f"P5/P50/P95 = <b>{d['joint_p5']:.3f} / {d['joint_p50']:.3f} / {d['joint_p95']:.3f}</b> "
                f"(Hc = {d['joint_p5'] * d['seepage_length_m']:.2f} / "
                f"{d['joint_p50'] * d['seepage_length_m']:.2f} / "
                f"{d['joint_p95'] * d['seepage_length_m']:.2f} m)<br>"
                f"<small>{html.escape(d.get('joint_rationale') or '')}</small></p>"
            )
        out += (
            f"<h2>Critical gradient Hc/L (piping progression)</h2>"
            f"<p>Sellmeijer baseline <b>{d['baseline_gradient']:.3f}</b>.</p>{joint}"
            f"<p>Sensitivity: product of independent factors "
            f"P5/P50/P95 = <b>{d['p5']:.3f} / {d['p50']:.3f} / {d['p95']:.3f}</b> "
            f"(Hc = {d['head_p5_m']:.2f} / {d['head_p50_m']:.2f} / {d['head_p95_m']:.2f} m)</p>"
            "<table><tr><th>Aspect</th><th>Category</th><th>Scale-dep.</th>"
            f"<th>Factor P5/P50/P95</th><th>Agents</th><th>Rationale</th></tr>{rows}</table>"
        )
    lessons = report.get("lessons_learned") or []
    charts = report.get("charts") or []
    if charts:
        out += "<h2>Charts</h2>" + "".join(
            f'<figure><img src="data:image/png;base64,{c["png_base64"]}" style="max-width:100%" '
            f'alt="{html.escape(c["title"])}"><figcaption><b>{html.escape(c["title"])}</b>: '
            f'{html.escape(c["caption"])}</figcaption></figure>'
            for c in charts
        )
    if lessons:
        out += "<h2>Lessons learned</h2><ul>" + "".join(f"<li>{html.escape(l)}</li>" for l in lessons) + "</ul>"
    return out


def render_html(report: Mapping[str, Any]) -> str:
    trace = report.get("trace") or []
    steps = "\n".join(_step(i, e) for i, e in enumerate(trace, 1))
    legend = "".join(
        f'<span class="chip" style="background:{c}">{html.escape(a)}</span>' for a, c in COLOURS.items()
    )
    turns = report.get("discussion") or []
    strip = ""
    if turns:
        strip = "<p>Floor: " + " ".join(
            f'<span class="chip" title="{html.escape(t["question"])}" '
            f'style="background:{COLOURS.get(t["speaker"], "#374151")}">{t["turn"]}·{html.escape(t["speaker"][:3])}</span>'
            for t in turns
        ) + "</p>"
    summary = _summary(report)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Roundtable {html.escape(str(report.get("case_id", "")))}</title>
<style>
body{{font-family:Segoe UI,sans-serif;max-width:980px;margin:2em auto;background:#f9fafb;color:#111}}
.chip{{color:#fff;padding:2px 10px;border-radius:12px;margin-right:6px;font-size:13px}}
.step{{display:flex;gap:14px;margin:10px 0}}
.step.director .card{{margin-right:18%;border-radius:14px 14px 14px 2px;background:#f1f5f9}}
.step.reply .card{{margin-left:18%;border-radius:14px 14px 2px 14px}}
.time{{width:56px;text-align:right;color:#6b7280;font-variant-numeric:tabular-nums;flex:none}}
.card{{flex:1;background:#fff;border-left:5px solid var(--c);border-radius:6px;padding:8px 14px;box-shadow:0 1px 3px #0002}}
.actor{{color:var(--c);font-weight:700}} .kind{{color:#6b7280;font-size:13px}}
.title{{margin:2px 0}} pre{{white-space:pre-wrap;background:#f3f4f6;padding:8px;border-radius:4px;font-size:12px}}
summary{{cursor:pointer;color:#6b7280;font-size:13px}} table{{border-collapse:collapse}}
td,th{{border:1px solid #d1d5db;padding:3px 8px}} .md{{font-size:14px}}
.chunk{{max-height:260px;overflow:auto}}
</style></head><body>
<h1>Roundtable: {html.escape(str(report.get("case_id", "")))}</h1>
<p>{legend}</p>
{strip}
{summary}
{steps or "<p>No trace in this report. Re-run the roundtable.</p>"}
</body></html>"""


def write_html(report: Mapping[str, Any] | Path | str, path: Path | str) -> Path:
    if not isinstance(report, Mapping):
        report = json.loads(Path(report).read_text(encoding="utf-8"))
    out = Path(path)
    out.write_text(render_html(report), encoding="utf-8")
    return out
