"""Presentation helpers: turn the run trace into a round-table picture and a conversation."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from typing import Any, Sequence

from agentic_piping.roundtable import SPECIALIST_NAMES, TraceEvent

SEATS = {
    "Director": ("🎙️", "#0f172a", "left:50%;top:2%"),
    "Experimental": ("🧪", "#d97706", "left:3%;top:42%"),
    "Physics": ("⚛️", "#2563eb", "left:97%;top:42%"),
    "Modelling": ("📐", "#059669", "left:50%;top:84%"),
    "Human": ("🧑", "#7c3aed", "left:12%;top:86%"),
}
ICONS = {name: icon for name, (icon, _, _) in SEATS.items()}
SNIPPET = 200


@dataclass(frozen=True)
class Message:
    speaker: str
    text: str
    addressed_to: str = ""


def conversation(events: Sequence[TraceEvent]) -> list[Message]:
    """Spoken contributions only: questions, replies, director summaries, steering, synthesis."""
    messages: list[Message] = []
    for event in events:
        if event.kind == "director" and event.title.startswith("Floor to "):
            messages.append(Message("Director", event.detail, event.title.removeprefix("Floor to ")))
        elif event.kind == "reply" and event.actor in SPECIALIST_NAMES:
            messages.append(Message(event.actor, event.detail))
        elif event.kind == "human":
            messages.append(Message("Human", event.detail))
        elif event.title == "Tool call: ask_human":
            try:
                summary = json.loads(event.detail).get("summary", "")
            except ValueError:
                summary = event.detail
            messages.append(Message("Director", summary, "Human"))
        elif event.kind == "response" and event.title == "Director message":
            messages.append(Message("Director", event.detail))
    return messages


def seat_states(events: Sequence[TraceEvent], running: bool, pending: bool) -> dict[str, str]:
    """'thinking' while a specialist owes an answer, 'speaking' for the director otherwise."""
    owed = {name: 0 for name in SPECIALIST_NAMES}
    for event in events:
        if event.kind == "director" and event.title.startswith("Floor to "):
            target = event.title.removeprefix("Floor to ")
            if target in owed:
                owed[target] += 1
        elif event.kind == "reply" and event.actor in owed:
            owed[event.actor] -= 1
    states = {name: "idle" for name in SEATS}
    if pending:
        states["Human"] = "your turn"
    elif running:
        busy = [name for name, count in owed.items() if count > 0]
        for name in busy:
            states[name] = "thinking"
        if not busy:
            states["Director"] = "speaking"
    return states


def latest_statements(messages: Sequence[Message]) -> dict[str, str]:
    latest: dict[str, str] = {}
    for message in messages:
        if message.speaker in SEATS:
            prefix = f"→ {message.addressed_to}: " if message.addressed_to else ""
            latest[message.speaker] = prefix + message.text
    return latest


def _snippet(text: str) -> str:
    return text if len(text) <= SNIPPET else text[: SNIPPET - 1] + "…"


def table_html(events: Sequence[TraceEvent], running: bool, pending: bool, title: str, rounds: int) -> str:
    states = seat_states(events, running, pending)
    latest = latest_statements(conversation(events))
    seats = []
    for name, (icon, colour, position) in SEATS.items():
        state = states[name]
        active = state in {"speaking", "thinking", "your turn"}
        full = latest.get(name, "")
        if full:
            escaped = html.escape(full)
            said = (
                f'<details class="said"><summary><span class="short">{html.escape(_snippet(full))}</span>'
                f'<span class="open">{escaped}</span></summary></details><div class="full">{escaped}</div>'
            )
        else:
            said = '<div class="said"><i>—</i></div>'
        seats.append(
            f'<div class="seat{" active" if active else ""}" style="{position};--c:{colour}">'
            f'<div class="who">{icon} {html.escape(name)}</div>'
            f'<div class="state">{html.escape(state)}</div>'
            f'{said}</div>'
        )
    return f"""
<style>
.rt {{position:relative;height:480px;margin:8px 0 24px}}
.rt .table {{position:absolute;left:18%;right:18%;top:20%;bottom:18%;border-radius:50%;
  background:radial-gradient(#8b5e34,#5b3a1a);box-shadow:inset 0 0 30px #0006,0 6px 18px #0004;
  display:flex;flex-direction:column;align-items:center;justify-content:center;color:#fff;text-align:center;padding:0 12%}}
.rt .table b{{font-size:1.1em}}
.rt .seat {{position:absolute;transform:translate(-50%,0);width:230px;background:#fff;color:#111;
  border:2px solid #d1d5db;border-left:6px solid var(--c);border-radius:12px;padding:8px 10px;font-size:13px;
  box-shadow:0 2px 8px #0002}}
.rt .seat.active {{border-color:var(--c);box-shadow:0 0 0 3px color-mix(in srgb,var(--c) 35%,transparent)}}
.rt .who{{font-weight:700;color:var(--c)}} .rt .state{{font-size:11px;color:#6b7280;text-transform:uppercase}}
.rt .said{{margin-top:4px;line-height:1.3}}
.rt .said summary{{cursor:pointer;list-style:none}} .rt .said summary::-webkit-details-marker{{display:none}}
.rt .short{{display:block;max-height:7.8em;overflow:hidden}}
.rt .open{{display:none;max-height:16em;overflow:auto}}
.rt .said[open] .short{{display:none}} .rt .said[open] .open{{display:block}}
.rt .open,.rt .full{{white-space:pre-wrap;line-height:1.3}}
.rt .full{{display:none;position:absolute;left:0;top:100%;width:100%;box-sizing:border-box;z-index:20;
  max-height:18em;overflow:auto;background:#fff;border:2px solid var(--c);border-radius:10px;padding:8px 10px;
  box-shadow:0 6px 18px #0005}}
.rt .seat:hover{{z-index:10}} .rt .seat:hover .full{{display:block}}
.rt .seat:has(details[open]) .full{{display:none}}
</style>
<div class="rt"><div class="table"><b>{html.escape(title)}</b><span>round {rounds}</span></div>{''.join(seats)}</div>
"""


def agent_positions(messages: Sequence[Message]) -> dict[str, dict[str, Any]]:
    """Per specialist: opening position, latest position and every statement in order."""
    positions: dict[str, dict[str, Any]] = {
        name: {"opening": "", "latest": "", "history": []} for name in SPECIALIST_NAMES
    }
    asked: dict[str, str] = {}
    for message in messages:
        if message.speaker == "Director" and message.addressed_to in positions:
            asked[message.addressed_to] = message.text
        elif message.speaker in positions:
            entry = positions[message.speaker]
            entry["history"].append((asked.pop(message.speaker, ""), message.text))
            entry["opening"] = entry["opening"] or message.text
            entry["latest"] = message.text
    return positions
