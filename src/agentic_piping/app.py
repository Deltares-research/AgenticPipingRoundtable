"""Streamlit front end for the Deep Agents roundtable.

Run locally:  streamlit run src/agentic_piping/app.py
The roundtable runs in a background thread; when the director asks for a human decision the
thread blocks until the answer is submitted in the browser.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import base64
import hmac
import json
import os
import queue
import tempfile
import threading
import time

import streamlit as st

from agentic_piping import attachments, cli
from agentic_piping.case_data import load_case
from agentic_piping.deep_roundtable import DeepRoundtableRunner, build_chat_model
from agentic_piping.roundtable import DISCUSSION_TURNS, SPECIALIST_NAMES
from agentic_piping.roundtable_view import (
    ICONS,
    agent_positions,
    conversation,
    table_html,
)
from agentic_piping.visualise import render_html

APPROVAL_PREFIX = "Director wants to compute the distribution"
DETAIL_LIMIT = 1500


class Job:
    """One roundtable run on a worker thread."""

    def __init__(self, runner: DeepRoundtableRunner, case, turns: int) -> None:
        self.runner = runner
        self.case = case
        self.turns = turns
        self.answers: queue.Queue[str] = queue.Queue()
        self.pending: str | None = None
        self.report = None
        self.error: str | None = None
        runner.human_input = self._ask
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _ask(self, message: str) -> str:
        self.pending = message
        try:
            return self.answers.get()
        finally:
            self.pending = None

    def _work(self) -> None:
        try:
            self.report = self.runner.run(self.case, turns=self.turns)
        except Exception as error:  # surfaced in the UI
            self.error = f"{type(error).__name__}: {error}"

    @property
    def running(self) -> bool:
        return self.thread.is_alive()


@st.cache_resource(show_spinner="Loading experimental data and literature indexes…")
def resources():
    return cli.load_resources()


def check_password() -> None:
    expected = os.environ.get("APP_PASSWORD", "")
    if not expected or st.session_state.get("authed"):
        return
    entered = st.text_input("Password", type="password")
    if entered and hmac.compare_digest(entered, expected):
        st.session_state["authed"] = True
        st.rerun()
    st.stop()


CASE_COLUMNS = ["section_id", "field", "value", "unit", "source", "location"]


def _scalar(text: str):
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text.lower(), text)


def _case_rows(raw: dict) -> list[dict]:
    rows = []
    for section in raw.get("sections", []):
        for field, observations in section.get("inputs", {}).items():
            for obs in observations:
                rows.append(
                    {
                        "section_id": section.get("section_id", ""),
                        "field": field,
                        "value": str(obs.get("value", "")),
                        "unit": obs.get("unit") or "",
                        "source": obs.get("source") or "",
                        "location": obs.get("location") or "",
                    }
                )
    return rows


def vision_model():
    settings = resources()[0]
    return build_chat_model(
        api_key=settings.api_key,
        endpoint=settings.endpoint,
        deployment_name=os.environ.get("AZURE_OPENAI_VISION_DEPLOYMENT") or settings.deployment_name,
        api_version=settings.api_version,
    )


def attachment_panel(records: list[dict]) -> None:
    """Upload figures/files, let the vision model read PSD values, and add reviewed rows to the table."""
    st.markdown("**Figures and files** (e.g. particle size distributions)")
    section_ids = sorted({str(r.get("section_id") or "").strip() for r in records} - {""})
    upload = st.file_uploader(
        "Attach a figure or file", type=["png", "jpg", "jpeg", "pdf", "csv", "xlsx"], key="attachment_upload"
    )
    section = st.selectbox("Section", section_ids, key="attachment_section") if section_ids else None
    if upload is not None and section and st.button("Read values from file"):
        folder = st.session_state.setdefault("attachment_dir", tempfile.mkdtemp(prefix="piping-attachments-"))
        number = len(st.session_state.get("attachments", [])) + 1
        path = Path(folder) / f"A{number}-{Path(upload.name).name}"
        path.write_bytes(upload.getvalue())
        try:
            kind = attachments.attachment_kind(upload.name)
            with st.spinner("Reading the file…"):
                result = attachments.extract_psd(vision_model() if kind != "table" else None, path, kind)
        except Exception as error:
            st.error(f"Could not read the file: {error}")
        else:
            st.session_state["psd_pending"] = {
                "attachment": {
                    "attachment_id": f"A{number}",
                    "section_id": section,
                    "filename": upload.name,
                    "kind": kind,
                    "path": str(path),
                    "summary": result.summary(),
                },
                "rows": attachments.case_rows(result, section, upload.name),
                "warnings": result.warnings,
                "confidence": result.confidence,
                "notes": result.notes,
            }
    pending = st.session_state.get("psd_pending")
    if pending:
        meta = pending["attachment"]
        if meta["kind"] == "image":
            st.image(meta["path"], caption=meta["filename"])
        st.caption(f"Extracted from {meta['filename']} (confidence {pending['confidence']}). {pending['notes']}")
        for warning in pending["warnings"]:
            st.warning(warning)
        reviewed = st.data_editor(
            pending["rows"], num_rows="dynamic", width="stretch", column_order=CASE_COLUMNS, key="psd_review"
        )
        if st.button("Add to case", type="primary"):
            new_rows = reviewed.to_dict("records") if hasattr(reviewed, "to_dict") else list(reviewed)
            st.session_state["typed_rows"] = [r for r in records if any(str(v).strip() for v in r.values())] + new_rows
            st.session_state.setdefault("attachments", []).append(meta)
            st.session_state.pop("typed_editor", None)
            st.session_state.pop("psd_pending", None)
            st.session_state.pop("psd_review", None)
            st.rerun()
    for item in st.session_state.get("attachments", []):
        st.caption(f"📎 {item['attachment_id']} · section {item['section_id']} · {item['filename']}")


def typed_case_text(collapsed: bool) -> str | None:
    """Build the case JSON from a form: case id plus one row per observation."""
    if "typed_rows" not in st.session_state:
        try:
            raw = json.loads(cli.DEFAULT_CASE.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        st.session_state["typed_rows"] = _case_rows(raw) or [dict.fromkeys(CASE_COLUMNS, "")]
        st.session_state["typed_id"] = raw.get("case_id", "my-case")
    with st.expander("Case inputs (one row per observation)", expanded=not collapsed):
        case_id = st.text_input("Case id", key="typed_id")
        table = st.data_editor(
            st.session_state["typed_rows"],
            num_rows="dynamic",
            width="stretch",
            column_order=CASE_COLUMNS,
            key="typed_editor",
        )
        st.caption("Each row is one observation. Several rows with the same section and field are alternative sources.")
        records = table.to_dict("records") if hasattr(table, "to_dict") else list(table)
        attachment_panel(records)
    sections: dict[str, dict[str, list]] = {}
    for row in records:
        section, field, value = (str(row.get(k) or "").strip() for k in ("section_id", "field", "value"))
        if not (section and field and value):
            continue
        obs = {"value": _scalar(value)}
        for key in ("unit", "source", "location"):
            if str(row.get(key) or "").strip():
                obs[key] = str(row[key]).strip()
        sections.setdefault(section, {}).setdefault(field, []).append(obs)
    if not sections:
        return None
    attached = [
        {k: v for k, v in item.items() if k != "preview"} for item in st.session_state.get("attachments", [])
    ]
    return json.dumps(
        {
            "case_id": case_id,
            "sections": [{"section_id": s, "inputs": inputs} for s, inputs in sections.items()],
            "attachments": [a for a in attached if a["section_id"] in sections],
        }
    )


def case_from_sidebar():
    source = st.sidebar.radio("Case input", ["Type in case", "Default case.json", "Upload JSON", "Paste JSON"])
    text = None
    if source == "Type in case":
        job = st.session_state.get("job")
        text = typed_case_text(collapsed=job is not None)
    elif source == "Default case.json":
        text = cli.DEFAULT_CASE.read_text(encoding="utf-8")
    elif source == "Upload JSON":
        upload = st.sidebar.file_uploader("Case file", type="json")
        text = upload.getvalue().decode("utf-8") if upload else None
    else:
        text = st.sidebar.text_area("Case JSON", height=200) or None
    if not text:
        return None
    try:
        json.loads(text)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
            handle.write(text)
        return load_case(Path(handle.name))
    except Exception as error:
        st.sidebar.error(f"Invalid case: {error}")
        return None


def render_events(events) -> None:
    for event in events:
        with st.expander(f"[{event.t:6.1f}s] {event.actor} · {event.kind} · {event.title}"):
            detail = event.detail
            st.markdown(detail[:DETAIL_LIMIT] + ("…" if len(detail) > DETAIL_LIMIT else ""))


def render_conversation(messages) -> None:
    for message in messages:
        avatar = ICONS.get(message.speaker, "💬")
        with st.chat_message(message.speaker, avatar=avatar):
            target = f" → **{message.addressed_to}**" if message.addressed_to else ""
            st.markdown(f"**{message.speaker}**{target}")
            st.markdown(message.text)


def render_conclusions(messages, report) -> None:
    positions = agent_positions(messages)
    for name, entry in positions.items():
        icon = ICONS[name]
        with st.expander(f"{icon} {name}", expanded=True):
            if not entry["latest"]:
                st.caption("Has not spoken yet.")
                continue
            st.markdown(f"**Latest conclusion:** {entry['latest']}")
            if entry["opening"] != entry["latest"]:
                st.markdown(f"**Opening position:** {entry['opening']}")
            if report and report.distributions:
                mine = [
                    f for f in report.to_dict()["distributions"][0]["factors"] if name in f["source_agents"]
                ]
                if mine:
                    st.markdown("**Factors the director attributed to this agent**")
                    st.dataframe(
                        [{k: f[k] for k in ("aspect", "p5", "p50", "p95", "rationale")} for f in mine],
                        width="stretch",
                    )
            if len(entry["history"]) > 1:
                st.markdown("**How the position developed**")
                for question, answer in entry["history"]:
                    st.markdown(f"- _{question or 'Opening analysis'}_ → {answer}")
    if report:
        with st.expander("🎙️ Director's conclusion", expanded=True):
            st.markdown(report.synthesis)
            for line in report.lessons_learned:
                st.markdown(f"- {line}")


def render_pending(job: Job) -> None:
    st.warning("The director needs your decision")
    st.markdown(job.pending)
    if job.pending.startswith(APPROVAL_PREFIX):
        left, right = st.columns(2)
        if left.button("Approve", type="primary"):
            job.answers.put("y")
            st.rerun()
        if right.button("Reject"):
            job.answers.put("n")
            st.rerun()
        return
    left, middle = st.columns(2)
    if left.button("Continue", type="primary"):
        job.answers.put("continue")
        st.rerun()
    if middle.button("Stop and synthesise"):
        job.answers.put("stop")
        st.rerun()
    with st.form("steer", clear_on_submit=True):
        steering = st.text_area("Steer the next question")
        if st.form_submit_button("Send steering") and steering.strip():
            job.answers.put(steering.strip())
            st.rerun()


def render_report(report) -> None:
    data = report.to_dict()
    st.success("Roundtable finished")
    st.subheader("Synthesis")
    st.markdown(report.synthesis)
    if report.distributions:
        st.subheader("Critical gradient Hc/L")
        rows = [
            {
                "Sellmeijer": round(d["baseline_gradient"], 3),
                "Joint P5": round(d["joint_p5"], 3),
                "Joint P50": round(d["joint_p50"], 3),
                "Joint P95": round(d["joint_p95"], 3),
                "Product P5": round(d["p5"], 3),
                "Product P50": round(d["p50"], 3),
                "Product P95": round(d["p95"], 3),
            }
            for d in data["distributions"]
        ]
        st.dataframe(rows, width="stretch")
        st.dataframe(
            [
                {k: f[k] for k in ("aspect", "category", "scale_dependent", "p5", "p50", "p95", "rationale")}
                for f in data["distributions"][0]["factors"]
            ],
            width="stretch",
        )
    if report.charts:
        st.subheader("Charts")
        for chart in report.charts:
            st.image(base64.b64decode(chart.png_base64), caption=f"{chart.title}: {chart.caption}")
    if report.lessons_learned:
        st.subheader("Lessons learned")
        st.markdown("\n".join(f"- {item}" for item in report.lessons_learned))
    left, right = st.columns(2)
    left.download_button(
        "Download JSON", json.dumps(data, ensure_ascii=False, indent=2), f"{report.case_id}.json", "application/json"
    )
    right.download_button("Download timeline (HTML)", render_html(data), f"{report.case_id}.html", "text/html")


def main() -> None:
    st.set_page_config(page_title="Agentic Piping Roundtable", layout="wide")
    st.title("Agentic Piping Roundtable")
    check_password()
    try:
        settings, _client, dataset, indexes = resources()
    except Exception as error:
        st.error(f"Setup failed: {error}")
        st.stop()

    case = case_from_sidebar()
    turns = st.sidebar.slider("Max follow-up rounds", 0, 10, DISCUSSION_TURNS)
    steer = st.sidebar.checkbox("Human steering after each round", value=True)
    approve = st.sidebar.checkbox("Approve factors before distribution", value=False)
    effort = st.sidebar.selectbox("Reasoning effort", ["(model default)", "low", "medium", "high"])
    job: Job | None = st.session_state.get("job")
    busy = job is not None and job.running
    if st.sidebar.button("Run roundtable", type="primary", disabled=case is None or busy):
        model = build_chat_model(
            api_key=settings.api_key,
            endpoint=settings.endpoint,
            deployment_name=settings.deployment_name,
            api_version=settings.api_version,
            reasoning_effort=None if effort.startswith("(") else effort,
        )
        runner = DeepRoundtableRunner(model, dataset, indexes, approve_factors=approve, steer=steer)
        job = st.session_state["job"] = Job(runner, case, turns)
        st.rerun()

    if job is None:
        st.info("Choose a case in the sidebar and press Run roundtable.")
        return
    events = list(job.runner.events)
    messages = conversation(events)
    follow_ups = max(0, sum(1 for m in messages if m.speaker == "Director" and m.addressed_to in SPECIALIST_NAMES) - len(SPECIALIST_NAMES))
    waiting = bool(job.pending)
    st.markdown(
        table_html(events, job.running, waiting, job.case.case_id, follow_ups), unsafe_allow_html=True
    )
    decision = st.container()
    talk, conclusions, result, trace = st.tabs(["💬 Conversation", "✅ Conclusions", "📊 Result", "🔍 Trace"])
    with talk:
        render_conversation(messages)
    with conclusions:
        render_conclusions(messages, job.report)
    with result:
        if job.report:
            render_report(job.report)
        else:
            st.caption("The result appears when the director has synthesised the discussion.")
    with trace:
        render_events(events)
    if job.error:
        st.error(job.error)
    elif waiting:
        with decision:
            render_pending(job)
    elif job.running:
        time.sleep(1)
        st.rerun()


main()
