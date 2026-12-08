"""Roundtable on the LangChain Deep Agents harness.

The director is the main deep agent; Experimental, Physics and Modelling are subagents with
isolated context. Deterministic code (Sellmeijer, lab matching, factor validation, Monte Carlo)
is exposed as tools, and the result is mapped back onto `RoundtableReport`.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from typing import Any, Callable, Literal, Mapping, Sequence

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from agentic_piping.attachments import view_attachment
from agentic_piping.case_data import SiteCase
from agentic_piping.charts import MAX_CHARTS, ChartError, ChartImage
from agentic_piping.charts import make_chart as make_chart_image
from agentic_piping.distribution import (
    GradientDistribution,
    combine,
    parse_factors,
    parse_joint,
    with_joint,
)
from agentic_piping.experimental_data import ExperimentalDataset
from agentic_piping.experimental_similarity import contribute, contribution_chunks
from agentic_piping.fines_data import fines_chunks
from agentic_piping.knowledge import EvidenceChunk, EvidenceIndex, log
from agentic_piping.roundtable import (
    DISCUSSION_TURNS,
    OBJECTIVE_CONTEXT,
    SPECIALIST_NAMES,
    SPECIALISTS,
    DiscussionTurn,
    RoundtableReport,
    SpecialistAnalysis,
    TraceEvent,
    _experimental_skill,
    _format_calculations,
    _format_evidence,
    _format_issues,
    _overall_calculation_status,
    _validate,
)
from agentic_piping.sellmeijer import calculate_sellmeijer_section

RECURSION_LIMIT = 150
MAX_REPLY_CHARS = 1000


class ReplyLimit(AgentMiddleware):
    """Specialists must answer in MAX_REPLY_CHARS; ask once for a rewrite, then truncate."""

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        result = handler(request)
        if request.tool_call["name"] != "task" or not isinstance(result, ToolMessage):
            return result
        text = _text(result.content)
        if len(text) <= MAX_REPLY_CHARS:
            return result
        args = dict(request.tool_call["args"])
        args["description"] = (
            f"{args.get('description', '')}\n\nYour previous reply was {len(text)} characters. "
            f"Rewrite it in at most {MAX_REPLY_CHARS} characters, keeping the quantified "
            "P5/P50/P95 multipliers."
        )
        result = handler(request.override(tool_call={**request.tool_call, "args": args}))
        if isinstance(result, ToolMessage) and len(_text(result.content)) > MAX_REPLY_CHARS:
            result.content = _text(result.content)[: MAX_REPLY_CHARS - 1] + "…"
        return result


class FactorInput(BaseModel):
    aspect: str
    category: Literal["erosion_resistance", "geohydrology"]
    scale_dependent: bool
    p5: float
    p50: float
    p95: float
    source_agents: list[str] = Field(default_factory=list)
    rationale: str


class JointInput(BaseModel):
    p5: float
    p50: float
    p95: float
    rationale: str


class Query(BaseModel):
    query: str = Field(description="Natural-language search query")
    limit: int = Field(default=5, ge=1, le=10)


class AttachmentQuery(BaseModel):
    attachment_id: str = Field(description="Attachment id listed in the case input")
    question: str = Field(description="What to read or check in the figure, e.g. gap grading or the fines tail")


class NoArgs(BaseModel):
    pass


class ChartInput(BaseModel):
    title: str = Field(description="Short chart title")
    caption: str = Field(description="One or two sentences telling the reader what the chart shows")
    code: str = Field(
        description=(
            "Python/matplotlib code body. No imports: `np`, `plt` and `data` are provided. Build the figure "
            "with plt.subplots(); do not save or show it. `data` holds the case and results, plus `values`."
        )
    )
    values: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra numbers to plot, available as data['values'], e.g. specialist P5/P50/P95 per round.",
    )


def director_prompt(turns: int, steer: bool = False) -> str:
    return (
        "You are the neutral director of a roundtable of three specialist subagents "
        f"({', '.join(SPECIALIST_NAMES)}) on backward erosion piping. {OBJECTIVE_CONTEXT} "
        "Your task is an expected distribution of the critical gradient Hc/L for piping progression, "
        "built from a correction-factor range (P5/P50/P95 multiplier on the Sellmeijer gradient) for "
        "each aspect: fines content, grading, exit type, anisotropy, layering, and whether each is "
        "scale-dependent.\n\n"
        "Workflow:\n"
        "1. Call get_case once. The Sellmeijer baseline is authoritative; never recompute it.\n"
        "2. Use write_todos to plan. Delegate the opening analysis to ALL THREE subagents in "
        "parallel (subagent_type = Experimental, Physics, Modelling). Tell each to reason "
        "carefully but reply in at most "
        f"{MAX_REPLY_CHARS} characters, with quantified P5/P50/P95 multipliers per aspect.\n"
        f"3. Then run at most {turns} focused follow-up rounds. Each is one question to one "
        "subagent that asks for a number or range, or to reconcile two experts' numbers. Pick the "
        "aspect with the largest disagreement or no range yet, never repeat an answered "
        "question, and spread the floor over the specialists. Stop earlier when ranges converge. "
        "Do not answer the questions yourself."
        + (
            " After the opening round and after every follow-up round call ask_human with a "
            f"summary (at most {MAX_REPLY_CHARS} characters) of where the discussion stands and "
            "your proposed next question. Obey the reply: 'continue' keeps going, 'stop' moves "
            "to step 4, anything else is steering that overrides your next question.\n"
            if steer
            else "\n"
        )
        + "4. Write the synthesis: what the discussion resolved, what stayed in disagreement, what "
        "is open, which view is more probable, and a 'Lessons learned' section. Cite evidence as "
        "'Physics E3'. Do not report a failure probability.\n"
        "5. Call propose_correction_factors (strictly 0 < p5 < p50 < p95, p95/p5 >= 1.1, never "
        "1.0/1.0/1.0, no double counting, plus your own 'joint' multiplier judged directly "
        "because the aspects overlap). If it returns an error, correct and call it again.\n"
        "6. Call compute_distribution, then explain the result visually: call make_chart two to four "
        "times (code is matplotlib, no imports; `np`, `plt` and `data` are provided). Suggested: the "
        "Hc/L P5/P50/P95 of the joint judgment and the factor product against the Sellmeijer baseline "
        "(data['distributions']), the P5-P95 range of each correction factor on a log axis "
        "(data['factors']), and how the specialists' ranges moved between rounds (put the numbers you "
        "collected in `values`). Label axes and units, and keep each caption to one or two sentences. If "
        "a call returns REJECTED, fix the code. Then end with your synthesis as the final message."
    )


def specialist_prompt(name: str) -> str:
    spec = next(item for item in SPECIALISTS if item.name == name)
    text = (
        f"{spec.instructions}\n\n"
        "Use get_case for the shared case input and search_literature for your own source "
        "Think through the problem carefully, but your reply MUST be at most "
        f"{MAX_REPLY_CHARS} characters in total: no preamble, no restating the question. For an "
        "opening analysis or a follow-up alike, give the key reasoning in a sentence or two and "
        "always end with your quantified P5/P50/P95 multiplier(s), labelling "
        "expert judgment where sources give no number. Cite sources tersely as 'source (locator)'. "
        "When the case lists attached figures, use view_attachment to check what the numbers alone "
        "cannot show (curve shape, gap grading, fines tail)."
    )
    if name == "Experimental":
        text += (
            "\n\nUse match_lab_tests for comparable laboratory tests and fines data.\n\n"
            + _experimental_skill()
        )
    return text


class DeepToolkit:
    """Tools and shared state for one case."""

    def __init__(
        self,
        case: SiteCase,
        datasets: ExperimentalDataset,
        evidence_indexes: Mapping[str, EvidenceIndex],
        vision_model: Any = None,
    ) -> None:
        self.case = case
        self.vision_model = vision_model
        self.datasets = datasets
        self.indexes = evidence_indexes
        self.issues = _validate(case)
        self.calculations = tuple(calculate_sellmeijer_section(s) for s in case.sections)
        self.evidence: dict[str, list[EvidenceChunk]] = {name: [] for name in SPECIALIST_NAMES}
        self.proposal: tuple[Any, Any, tuple[str, ...]] | None = None
        self.distributions: tuple[GradientDistribution, ...] = ()
        self.charts: list[ChartImage] = []

    def chart_data(self, values: Mapping[str, Any]) -> dict[str, Any]:
        sections = [
            {
                "section_id": s.section_id,
                "sellmeijer_gradient": c.result.critical_gradient if c.result else None,
                "seepage_length_m": (
                    c.result.critical_head_m / c.result.critical_gradient if c.result else None
                ),
            }
            for s, c in zip(self.case.sections, self.calculations)
        ]
        proposal = None
        if self.proposal:
            proposal = [
                {"aspect": f.aspect, "category": f.category, "scale_dependent": f.scale_dependent,
                 "p5": f.p5, "p50": f.p50, "p95": f.p95}
                for f in self.proposal[0]
            ]
        return {
            "case_id": self.case.case_id,
            "sections": sections,
            "factors": proposal,
            "distributions": [asdict(d) for d in self.distributions],
            "values": dict(values),
        }

    def make_chart(self, title: str, caption: str, code: str, values: dict[str, Any] | None = None) -> str:
        if len(self.charts) >= MAX_CHARTS:
            return f"REJECTED: at most {MAX_CHARTS} charts per run."
        try:
            self.charts.append(make_chart_image(title, caption, code, self.chart_data(values or {})))
        except ChartError as error:
            return f"REJECTED: {error}. Fix the code and call make_chart again."
        return f"Chart {len(self.charts)} saved: {title}."

    def _remember(self, role: str, chunks: Sequence[EvidenceChunk]) -> None:
        known = {(c.source, c.locator) for c in self.evidence[role]}
        for chunk in chunks:
            if (chunk.source, chunk.locator) not in known:
                known.add((chunk.source, chunk.locator))
                self.evidence[role].append(chunk)

    def get_case(self) -> str:
        attachments = ""
        if self.case.attachments:
            lines = [
                f"- {a.attachment_id} (section {a.section_id}, {a.filename}): {a.summary or 'no summary'}"
                for a in self.case.attachments
            ]
            attachments = (
                "Attached figures/files (values read from them are already in the case input with "
                "source 'figure:<file>'; call view_attachment to inspect the original):\n"
                + "\n".join(lines)
                + "\n\n"
            )
        return (
            f"Case input:\n{json.dumps(asdict(self.case), ensure_ascii=False, indent=2)}\n\n"
            f"{attachments}"
            f"Sellmeijer equation [3] per-section calculation:\n"
            f"{_format_calculations(self.calculations)}\n\n"
            f"Case quality issues:\n{_format_issues(self.issues)}"
        )

    def _view_attachment(self, attachment_id: str, question: str) -> str:
        attachment = next((a for a in self.case.attachments if a.attachment_id == attachment_id), None)
        if attachment is None:
            known = ", ".join(a.attachment_id for a in self.case.attachments) or "none"
            return f"Unknown attachment {attachment_id!r}. Available: {known}."
        if self.vision_model is None:
            return "No vision model is available to inspect attachments."
        try:
            return view_attachment(self.vision_model, attachment, question)
        except Exception as error:
            return f"Could not read the attachment: {error}"

    def _search(self, role: str, query: str, limit: int) -> str:
        results = self.indexes[role.casefold()].search_vector(query, limit=limit)
        chunks = [item.chunk for item in results]
        self._remember(role, chunks)
        return _format_evidence(chunks)

    def _lab_tests(self) -> str:
        chunks: list[EvidenceChunk] = []
        for section, calculation in zip(self.case.sections, self.calculations):
            chunks.extend(contribution_chunks(contribute(self.datasets, section, calculation)))
            chunks.extend(fines_chunks(section))
        self._remember("Experimental", chunks)
        return _format_evidence(chunks)

    def propose_correction_factors(
        self, factors: list[FactorInput], joint: JointInput, lessons_learned: list[str]
    ) -> str:
        try:
            parsed = parse_factors([item.model_dump() for item in factors])
            parsed_joint = parse_joint(joint.model_dump())
        except Exception as error:
            return f"REJECTED: {error}. Correct the ranges and call again."
        if not parsed:
            return "REJECTED: at least one factor is required."
        self.proposal = (parsed, parsed_joint, tuple(lessons_learned))
        return f"Accepted {len(parsed)} factors and the joint multiplier. Now call compute_distribution."

    def compute_distribution(self) -> str:
        if self.proposal is None:
            return "No accepted proposal yet. Call propose_correction_factors first."
        factors, joint, _ = self.proposal
        self.distributions = tuple(
            with_joint(
                combine(
                    item.result.critical_gradient,
                    item.result.critical_head_m / item.result.critical_gradient,
                    factors,
                ),
                joint,
            )
            for item in self.calculations
            if item.result
        )
        if not self.distributions:
            return "No section has a computed Sellmeijer baseline, so no distribution was produced."
        return "\n".join(
            f"Hc/L P5/P50/P95: joint {d.joint_p5:.3f}/{d.joint_p50:.3f}/{d.joint_p95:.3f}; "
            f"independent product {d.p5:.3f}/{d.p50:.3f}/{d.p95:.3f}; "
            f"Sellmeijer {d.baseline_gradient:.3f}"
            for d in self.distributions
        )

    def tools_for(self, role: str) -> list[BaseTool]:
        tools: list[BaseTool] = [
            StructuredTool.from_function(
                self.get_case, name="get_case", args_schema=NoArgs,
                description="Shared case input, Sellmeijer calculation and case quality issues.",
            ),
            StructuredTool.from_function(
                lambda query, limit=5: self._search(role, query, limit),
                name="search_literature",
                args_schema=Query,
                description=f"Search the {role} literature index; returns cited excerpts.",
            ),
        ]
        if self.case.attachments:
            tools.append(
                StructuredTool.from_function(
                    self._view_attachment,
                    name="view_attachment",
                    args_schema=AttachmentQuery,
                    description="Look at an attached figure (e.g. a particle size distribution) and answer a question about it.",
                )
            )
        if role == "Experimental":
            tools.append(
                StructuredTool.from_function(
                    self._lab_tests, name="match_lab_tests", args_schema=NoArgs,
                    description="Similar laboratory tests and fines/exit-type statistics for the case.",
                )
            )
        return tools

    def ask_human(self, summary: str) -> str:
        reply = interrupt({"type": "steer", "summary": summary})
        return f"Human reply: {reply}"

    def director_tools(self, steer: bool = False) -> list[BaseTool]:
        tools = self._director_tools()
        if steer:
            tools.append(
                StructuredTool.from_function(
                    self.ask_human,
                    name="ask_human",
                    description=(
                        "Pause and show the human a short summary of the discussion. Returns "
                        "'continue', 'stop' or steering instructions."
                    ),
                )
            )
        return tools

    def _director_tools(self) -> list[BaseTool]:
        return [
            StructuredTool.from_function(
                self.get_case, name="get_case", args_schema=NoArgs,
                description="Shared case input, Sellmeijer calculation and case quality issues.",
            ),
            StructuredTool.from_function(
                self.propose_correction_factors,
                name="propose_correction_factors",
                description=(
                    "Validate and store correction-factor ranges (multipliers on the Sellmeijer "
                    "gradient), the director's joint multiplier and lessons learned."
                ),
            ),
            StructuredTool.from_function(
                self.compute_distribution, name="compute_distribution", args_schema=NoArgs,
                description="Propagate the accepted factors onto the Sellmeijer baseline (Monte Carlo).",
            ),
            StructuredTool.from_function(
                self.make_chart, name="make_chart", args_schema=ChartInput,
                description=(
                    "Render a matplotlib chart that explains the discussion or the result. The code runs "
                    "in a restricted process; `data` has sections (Sellmeijer baseline), factors, "
                    "distributions (after compute_distribution) and your own `values`. Returns an error to fix."
                ),
            ),
        ]


def build_chat_model(
    *, api_key: str, endpoint: str, deployment_name: str, api_version: str,
    reasoning_effort: str | None = None,
) -> Any:
    from langchain_openai import AzureChatOpenAI

    # Reasoning models reject function tools + reasoning on /chat/completions; use /responses.
    extra = {"reasoning": {"effort": reasoning_effort}} if reasoning_effort else {}
    return AzureChatOpenAI(
        azure_deployment=deployment_name,
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
        use_responses_api=True,
        **extra,
    )


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, (str, dict))
        )
    return str(content or "")


class DeepRoundtableRunner:
    def __init__(
        self,
        model: Any,
        datasets: ExperimentalDataset,
        evidence_indexes: Mapping[str, EvidenceIndex],
        checkpointer: Any = None,
        approve_factors: bool = False,
        steer: bool = False,
        human_input: Callable[[str], str] | None = None,
    ) -> None:
        missing = {"experimental", "physics", "modelling"} - set(evidence_indexes)
        if missing:
            raise ValueError(f"Missing evidence indexes: {', '.join(sorted(missing))}")
        self.model = model
        self.datasets = datasets
        self.indexes = evidence_indexes
        self.checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
        self.persistent = checkpointer is not None
        self.approve_factors = approve_factors
        self.steer = steer
        self.human_input = human_input or (lambda message: input(f"\n--- Director ---\n{message}\n> "))
        self.events: list[TraceEvent] = []
        self._start = time.monotonic()

    def ask_human(self, summary: str) -> str:
        message = f"{summary}\n\nReply 'continue', 'stop', or steering text."
        return self.human_input(message).strip() or "continue"

    def _emit(self, actor: str, kind: str, title: str, detail: str = "", items: Sequence[str] = ()) -> None:
        self.events.append(
            TraceEvent(round(time.monotonic() - self._start, 2), actor, kind, title, detail, tuple(items))
        )

    def build_agent(self, toolkit: DeepToolkit, turns: int) -> Any:
        from deepagents import create_deep_agent

        subagents = [
            {
                "name": spec.name,
                "description": f"{spec.name} specialist of the piping roundtable.",
                "system_prompt": specialist_prompt(spec.name),
                "tools": toolkit.tools_for(spec.name),
            }
            for spec in SPECIALISTS
        ]
        return create_deep_agent(
            model=self.model,
            tools=toolkit.director_tools(self.steer),
            system_prompt=director_prompt(turns, self.steer),
            subagents=subagents,
            middleware=[ReplyLimit()],
            checkpointer=self.checkpointer,
            interrupt_on={"compute_distribution": True} if self.approve_factors else None,
            name="director",
        )

    def run(
        self,
        case: SiteCase,
        turns: int = DISCUSSION_TURNS,
        thread_id: str | None = None,
        resume: bool = False,
    ) -> RoundtableReport:
        from langgraph.types import Command

        if resume and not (thread_id and self.persistent):
            raise ValueError("Resuming needs a thread id and a checkpointer")
        self.events = []
        self._calls: dict[str, dict[str, Any]] = {}
        self._start = time.monotonic()
        toolkit = DeepToolkit(case, self.datasets, self.indexes, vision_model=self.model)
        agent = self.build_agent(toolkit, turns)
        thread_id = thread_id or uuid.uuid4().hex
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
        log.info("Deep roundtable thread %s (resume=%s)", thread_id, resume)
        self._emit(
            "Case", "case", f"Loaded case {case.case_id}", f"{len(case.sections)} section(s); thread {thread_id}"
        )
        self._emit(
            "Modelling",
            "calculation",
            f"Sellmeijer equation [3]: {_overall_calculation_status(toolkit.calculations)}",
            f"{len(toolkit.issues)} case issues",
        )
        payload: Any = None if resume else {
            "messages": [
                {
                    "role": "user",
                    "content": f"Run the roundtable for case {case.case_id}.\n\n{toolkit.get_case()}",
                }
            ]
        }
        seen = 0
        while True:
            pending: list[Any] = []
            for state in agent.stream(payload, config, stream_mode="values"):
                if "__interrupt__" in state:
                    pending = list(state["__interrupt__"])
                    continue
                messages = state.get("messages", [])
                for message in messages[seen:]:
                    self._trace(message)
                seen = len(messages)
            if not pending:
                break
            value = pending[0].value
            if isinstance(value, dict) and value.get("type") == "steer":
                reply = self.ask_human(str(value["summary"]))
                self._emit("Human", "human", "Steering", reply)
                payload = Command(resume=reply)
                continue
            answer = self.human_input(
                "Director wants to compute the distribution. Reply 'y' to approve; anything else rejects."
            ).strip().lower()
            decision = {"type": "approve"} if answer == "y" else {
                "type": "reject", "message": "The user rejected the factors; revise or stop.",
            }
            payload = Command(resume={"decisions": [decision]})
        final = agent.get_state(config).values
        return self._report(case, toolkit, final.get("messages", []))

    def _trace(self, message: BaseMessage) -> None:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["name"] == "task":
                    self._calls[call["id"]] = call["args"]
                    target = call["args"].get("subagent_type", "?")
                    self._emit("Director", "director", f"Floor to {target}", str(call["args"].get("description", "")))
                else:
                    self._emit("Director", "prompt", f"Tool call: {call['name']}", json.dumps(call["args"], default=str)[:2000])
            if _text(message.content) and not message.tool_calls:
                self._emit("Synthesis", "response", "Director message", _text(message.content))
        elif isinstance(message, ToolMessage):
            if message.name == "task":
                role = str(self._calls.get(message.tool_call_id, {}).get("subagent_type", ""))
                role = next((n for n in SPECIALIST_NAMES if n.casefold() == role.casefold()), "Director")
                self._emit(role, "reply", f"{role} replies", _text(message.content))
                return
            kind = "retrieval" if message.name in {"search_literature", "match_lab_tests", "get_case"} else "reply"
            self._emit("Director", kind, f"Result: {message.name}", _text(message.content))

    def _report(self, case: SiteCase, toolkit: DeepToolkit, messages: Sequence[BaseMessage]) -> RoundtableReport:
        calls: dict[str, dict[str, Any]] = {}
        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    if call["name"] == "task":
                        calls[call["id"]] = call["args"]
        analyses: dict[str, SpecialistAnalysis] = {}
        discussion: list[DiscussionTurn] = []
        for message in messages:
            if not isinstance(message, ToolMessage) or message.tool_call_id not in calls:
                continue
            args = calls[message.tool_call_id]
            role = str(args.get("subagent_type", ""))
            canonical = next((n for n in SPECIALIST_NAMES if n.casefold() == role.casefold()), None)
            if canonical is None:
                continue
            answer = _text(message.content)
            if canonical not in analyses:
                analyses[canonical] = SpecialistAnalysis(canonical, answer, ())
            else:
                discussion.append(
                    DiscussionTurn(len(discussion) + 1, canonical, str(args.get("description", "")), "", answer)
                )
        analyses_out = tuple(
            SpecialistAnalysis(name, analyses[name].response, tuple(toolkit.evidence[name]))
            for name in SPECIALIST_NAMES
            if name in analyses
        )
        synthesis = next(
            (_text(m.content) for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls and _text(m.content)),
            "",
        )
        lessons = toolkit.proposal[2] if toolkit.proposal else ()
        return RoundtableReport(
            case_id=case.case_id,
            case=case,
            calculation_status=_overall_calculation_status(toolkit.calculations),
            calculations=toolkit.calculations,
            case_issues=toolkit.issues,
            analyses=analyses_out,
            synthesis=synthesis,
            trace=tuple(self.events),
            discussion=tuple(discussion),
            distributions=toolkit.distributions,
            lessons_learned=lessons,
            charts=tuple(toolkit.charts),
        )
