from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from dotenv import load_dotenv
from openai import AzureOpenAI

from agentic_piping.case_data import load_case
from agentic_piping.experimental_data import TABLE_SHEETS, load_experimental_dataset
from agentic_piping.knowledge import AzureEmbeddingService, build_evidence_index, log
from agentic_piping.roundtable import DISCUSSION_TURNS, RoundtableRunner
from agentic_piping.visualise import write_html


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKBOOK = (
    WORKSPACE_ROOT
    / "data"
    / "ExpirementalAgent"
    / "Combined spreadsheet_bee_v11.xlsx"
)
DEFAULT_CASE = WORKSPACE_ROOT / "case.json"
DEFAULT_OUTPUT = WORKSPACE_ROOT / "output.json"
CHECKPOINT_DB = WORKSPACE_ROOT / ".cache" / "deep-checkpoints.sqlite"


@dataclass(frozen=True)
class AzureOpenAISettings:
    api_key: str
    endpoint: str
    deployment_name: str
    embedding_deployment_name: str
    api_version: str


def _azure_settings_from_env(environment: Mapping[str, str]) -> AzureOpenAISettings:
    variable_names = {
        "api_key": "AZURE_OPENAI_API_KEY",
        "endpoint": "AZURE_OPENAI_ENDPOINT",
        "deployment_name": "AZURE_OPENAI_DEPLOYMENT_NAME",
        "embedding_deployment_name": "AZURE_OPENAI_DEPLOYMENT_EMBEDDINGS",
        "api_version": "AZURE_OPENAI_API_VERSION",
    }
    values = {field: environment.get(name, "").strip() for field, name in variable_names.items()}
    missing = [variable_names[field] for field, value in values.items() if not value]
    if missing:
        raise ValueError(
            "Set the required Azure OpenAI variables in the workspace .env file: "
            + ", ".join(missing)
        )
    return AzureOpenAISettings(**values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic-piping")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("inspect-data")
    run = sub.add_parser("roundtable")
    run.add_argument("case", nargs="?", type=Path, default=DEFAULT_CASE)
    run.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run.add_argument("--engine", choices=("legacy", "deep"), default="legacy")
    run.add_argument("--thread-id", help="Deep engine: checkpoint thread id")
    run.add_argument("--resume", action="store_true", help="Deep engine: continue --thread-id")
    run.add_argument(
        "--approve-factors",
        action="store_true",
        help="Deep engine: ask before the distribution is computed",
    )
    run.add_argument(
        "--steer",
        action="store_true",
        help="Deep engine: pause after each round so you can continue, stop or steer",
    )
    args = parser.parse_args(argv)
    if args.command == "inspect-data":
        return _inspect_data(DEFAULT_WORKBOOK)
    if args.command == "roundtable":
        return _run_roundtable(
            args.case, args.output, args.engine, args.thread_id, args.resume,
            args.approve_factors, args.steer,
        )
    return _run_roundtable(DEFAULT_CASE, DEFAULT_OUTPUT)



def _inspect_data(workbook_path: Path) -> int:
    dataset = load_experimental_dataset(workbook_path)
    print(f"Workbook: {dataset.source_path}")
    for table_name, sheet_name in TABLE_SHEETS.items():
        print(f"{table_name}: {len(dataset.table(table_name))} rows ({sheet_name})")
    if dataset.issues:
        print("Data-quality findings:")
        for issue in dataset.issues:
            examples = f" Examples: {', '.join(issue.examples)}" if issue.examples else ""
            print(f"- {issue.code}: {issue.message}{examples}")
    else:
        print("No data-quality findings.")
    return 0


def _run_deep(settings, dataset, indexes, case, turns, thread_id, resume, approve_factors, steer):
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    from agentic_piping.deep_roundtable import DeepRoundtableRunner, build_chat_model

    model = build_chat_model(
        api_key=settings.api_key,
        endpoint=settings.endpoint,
        deployment_name=settings.deployment_name,
        api_version=settings.api_version,
        reasoning_effort=os.environ.get("AZURE_OPENAI_REASONING_EFFORT", "").strip() or None,
    )
    CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    try:
        runner = DeepRoundtableRunner(
            model, dataset, indexes, SqliteSaver(connection), approve_factors, steer
        )
        return runner.run(case, turns=turns, thread_id=thread_id, resume=resume)
    finally:
        connection.close()


def load_resources() -> tuple[AzureOpenAISettings, AzureOpenAI, Any, dict[str, Any]]:
    """Azure settings, client, experimental workbook and per-role evidence indexes."""
    load_dotenv(WORKSPACE_ROOT / ".env")
    settings = _azure_settings_from_env(os.environ)
    client = AzureOpenAI(
        api_key=settings.api_key,
        azure_endpoint=settings.endpoint,
        api_version=settings.api_version,
    )
    embeddings = AzureEmbeddingService(client, settings.embedding_deployment_name)
    # test that the embeddings service is working
    _ = embeddings.embed(["test"])
    dataset = load_experimental_dataset(DEFAULT_WORKBOOK)
    source_roots = {
        "experimental": WORKSPACE_ROOT / "data" / "ExpirementalAgent",
        "physics": WORKSPACE_ROOT / "data" / "Physics agent",
        "modelling": WORKSPACE_ROOT / "data" / "Modelling agent",
    }
    index_cache = WORKSPACE_ROOT / ".cache" / "evidence-index"
    indexes = {
        role: build_evidence_index(
            {role: root},
            workspace_root=WORKSPACE_ROOT,
            embeddings=embeddings,
            cache_dir=index_cache,
            allow_build=False,
        )
        for role, root in source_roots.items()
    }
    return settings, client, dataset, indexes


def _run_roundtable(
    case_path: Path,
    output_path: Path,
    engine: str = "legacy",
    thread_id: str | None = None,
    resume: bool = False,
    approve_factors: bool = False,
    steer: bool = False,
) -> int:
    settings, client, dataset, indexes = load_resources()
    case = load_case(case_path)
    log.info(
        "Loaded case %s (%d sections) and workbook (%d measurements)",
        case.case_id,
        len(case.sections),
        len(dataset.table("measurements")),
    )
    log.info("Starting %s roundtable for case %s", engine, case.case_id)
    turns = int(os.environ.get("ROUNDTABLE_TURNS", DISCUSSION_TURNS))
    if engine == "deep":
        report = _run_deep(
            settings, dataset, indexes, case, turns, thread_id, resume, approve_factors, steer
        )
    else:
        runner = RoundtableRunner(
            client=client,
            model=settings.deployment_name,
            datasets=dataset,
            evidence_indexes=indexes,
        )
        report = runner.run(case, turns=turns)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Report written to {output_path}")
    html_path = write_html(report.to_dict(), output_path.with_suffix(".html"))
    print(f"Timeline written to {html_path}")
    print(f"Critical-head calculation: {report.calculation_status}")
    for calculation in report.calculations:
        if calculation.result is None:
            missing = (
                f" Missing: {', '.join(calculation.missing_fields)}."
                if calculation.missing_fields
                else ""
            )
            detail = calculation.message or "No calculation result."
            print(f"  {calculation.section_id}: {calculation.status}. {detail}{missing}")
            continue
        result = calculation.result
        print(
            f"  {calculation.section_id}: Hc={result.critical_head_m:.6g} m "
            f"(FR={result.resistance_factor:.6g}, FS={result.scale_factor:.6g}, "
            f"FG={result.geometry_factor:.6g})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())