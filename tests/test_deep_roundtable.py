from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agentic_piping.case_data import load_case
from agentic_piping.deep_roundtable import (
    DeepRoundtableRunner,
    DeepToolkit,
    FactorInput,
    JointInput,
)
from agentic_piping.knowledge import EvidenceChunk, RankedEvidence

CASE = Path(__file__).resolve().parents[1] / "case.json"


class StubIndex:
    def search_vector(self, query: str, *, limit: int = 6):
        return (RankedEvidence(EvidenceChunk("stub.pdf", "page 1", f"excerpt for {query}"), 1.0),)


class ScriptedModel(BaseChatModel):
    """Director follows a fixed script keyed on the tool results seen so far."""

    steer: bool = False
    verbose: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        system = str(messages[0].content)
        done = [m.name for m in messages if isinstance(m, ToolMessage)]
        if "neutral director" not in system:
            rewrite = "Rewrite it in at most" in str(messages[-1].content) or any(
                "Rewrite it in at most" in str(m.content) for m in messages
            )
            long = self.verbose and not rewrite
            message = AIMessage(content="x" * 900 if long else "Fines 0.8 / 0.95 / 1.1 (expert judgment).")
        elif "task" not in done:
            message = AIMessage(
                content="",
                tool_calls=[
                    {"name": "task", "id": f"t{i}", "args": {"description": "Opening analysis", "subagent_type": role}}
                    for i, role in enumerate(("Experimental", "Physics", "Modelling"))
                ],
            )
        elif self.steer and "ask_human" not in done:
            message = AIMessage(
                content="",
                tool_calls=[{"name": "ask_human", "id": "h1", "args": {"summary": "Opening done; next: fines?"}}],
            )
        elif done.count("task") == 3:
            reply = next(m.content for m in messages if isinstance(m, ToolMessage) and m.name == "ask_human") if self.steer else ""
            question = "Focus on anisotropy" if "anisotropy" in str(reply) else "Fines range?"
            message = AIMessage(
                content="",
                tool_calls=[{"name": "task", "id": "t9", "args": {"description": question, "subagent_type": "Physics"}}],
            )
        elif "propose_correction_factors" not in done:
            factor = {
                "aspect": "fines", "category": "erosion_resistance", "scale_dependent": False,
                "p5": 0.7, "p50": 0.9, "p95": 1.1, "source_agents": ["Physics"], "rationale": "judgment",
            }
            message = AIMessage(
                content="",
                tool_calls=[{
                    "name": "propose_correction_factors", "id": "p1",
                    "args": {
                        "factors": [factor],
                        "joint": {"p5": 0.6, "p50": 0.9, "p95": 1.2, "rationale": "overlap"},
                        "lessons_learned": ["Quantify early"],
                    },
                }],
            )
        elif "compute_distribution" not in done:
            message = AIMessage(content="", tool_calls=[{"name": "compute_distribution", "id": "c1", "args": {}}])
        else:
            message = AIMessage(content="Final synthesis. Lessons learned: quantify early.")
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture
def toolkit() -> DeepToolkit:
    return DeepToolkit(load_case(CASE), None, {k: StubIndex() for k in ("experimental", "physics", "modelling")})


def _factor(**overrides: Any) -> FactorInput:
    values = dict(aspect="fines", category="erosion_resistance", scale_dependent=False,
                  p5=0.7, p50=0.9, p95=1.1, rationale="r")
    return FactorInput(**{**values, **overrides})


def test_director_chart_tool_saves_and_rejects(toolkit: DeepToolkit) -> None:
    joint = JointInput(p5=0.6, p50=0.9, p95=1.2, rationale="r")
    toolkit.propose_correction_factors([_factor()], joint, [])
    toolkit.compute_distribution()
    code = "fig, ax = plt.subplots()\nax.barh([f['aspect'] for f in data['factors']], [f['p50'] for f in data['factors']])"
    assert toolkit.make_chart("Factors", "P50 per aspect", code).startswith("Chart 1 saved")
    assert toolkit.make_chart("Bad", "x", "import os").startswith("REJECTED")
    assert len(toolkit.charts) == 1 and toolkit.charts[0].png_base64


def test_rejects_degenerate_factor_and_accepts_valid(toolkit: DeepToolkit) -> None:
    joint = JointInput(p5=0.6, p50=0.9, p95=1.2, rationale="r")
    rejected = toolkit.propose_correction_factors([_factor(p5=1.0, p50=1.0, p95=1.0)], joint, [])
    assert rejected.startswith("REJECTED") and toolkit.proposal is None
    assert toolkit.compute_distribution().startswith("No accepted proposal")
    assert toolkit.propose_correction_factors([_factor()], joint, ["x"]).startswith("Accepted")


def test_search_tool_records_evidence_per_role(toolkit: DeepToolkit) -> None:
    tool = next(t for t in toolkit.tools_for("Physics") if t.name == "search_literature")
    assert "stub.pdf" in tool.invoke({"query": "fines"})
    assert [c.source for c in toolkit.evidence["Physics"]] == ["stub.pdf"]
    assert toolkit.evidence["Modelling"] == []


def test_full_agent_run_maps_to_report(toolkit: DeepToolkit) -> None:
    runner = DeepRoundtableRunner(ScriptedModel(), None, toolkit.indexes)
    report = runner.run(toolkit.case, turns=1)
    assert {a.role for a in report.analyses} == {"Experimental", "Physics", "Modelling"}
    assert [t.speaker for t in report.discussion] == ["Physics"]
    assert report.synthesis.startswith("Final synthesis")
    assert report.lessons_learned == ("Quantify early",)
    if report.calculation_status == "computed":
        assert report.distributions and report.distributions[0].joint_p50 is not None
    assert any(event.kind == "director" for event in report.trace)
    report.to_dict()


def test_roundtable_view_attributes_replies_to_each_agent(toolkit: DeepToolkit) -> None:
    from agentic_piping.roundtable_view import agent_positions, conversation, seat_states, table_html

    runner = DeepRoundtableRunner(ScriptedModel(), None, toolkit.indexes)
    report = runner.run(toolkit.case, turns=1)
    messages = conversation(report.trace)
    positions = agent_positions(messages)
    assert all(positions[name]["latest"] for name in ("Experimental", "Physics", "Modelling"))
    assert len(positions["Physics"]["history"]) == 2
    assert seat_states(report.trace, running=False, pending=False)["Physics"] == "idle"
    assert seat_states(report.trace[:4], running=True, pending=False)["Experimental"] == "thinking"
    page = table_html(report.trace, False, False, "<case>", 1)
    assert "&lt;case&gt;" in page and "Physics" in page


def test_replies_are_capped_at_600_characters(toolkit: DeepToolkit) -> None:
    runner = DeepRoundtableRunner(ScriptedModel(verbose=True), None, toolkit.indexes)
    report = runner.run(toolkit.case, turns=1)
    assert report.analyses and all(len(a.response) <= 600 for a in report.analyses)
    assert all(len(t.answer) <= 600 for t in report.discussion)


def test_human_steering_reaches_the_director(toolkit: DeepToolkit) -> None:
    prompts: list[str] = []

    def human(prompt: str) -> str:
        prompts.append(prompt)
        return "focus on anisotropy"

    runner = DeepRoundtableRunner(ScriptedModel(steer=True), None, toolkit.indexes, steer=True, human_input=human)
    report = runner.run(toolkit.case, turns=1)
    assert len(prompts) == 1
    assert report.discussion[0].question == "Focus on anisotropy"
    assert any(e.kind == "human" and "anisotropy" in e.detail for e in report.trace)
    assert report.synthesis.startswith("Final synthesis")
