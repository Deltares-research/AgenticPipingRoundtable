from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AzureOpenAI

from agentic_piping.cli import _azure_settings_from_env
from agentic_piping.knowledge import (
    SUPPORTED_SUFFIXES,
    AzureEmbeddingService,
    build_evidence_index,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
MODELLING_DOCUMENTS = WORKSPACE_ROOT / "data" / "Modelling agent"
INDEX_CACHE = WORKSPACE_ROOT / ".cache" / "evidence-index"


def main() -> int:
    load_dotenv(WORKSPACE_ROOT / ".env")
    settings = _azure_settings_from_env(os.environ)
    source_files = [
        path
        for path in MODELLING_DOCUMENTS.rglob("*")
        if path.is_file() and path.suffix.casefold() in SUPPORTED_SUFFIXES
    ]
    if not source_files:
        raise FileNotFoundError(
            f"No PDF or DOCX documents found under {MODELLING_DOCUMENTS}"
        )

    client = AzureOpenAI(
        api_key=settings.api_key,
        azure_endpoint=settings.endpoint,
        api_version=settings.api_version,
    )
    embeddings = AzureEmbeddingService(client, settings.embedding_deployment_name)
    index = build_evidence_index(
        {"modelling": MODELLING_DOCUMENTS},
        workspace_root=WORKSPACE_ROOT,
        embeddings=embeddings,
        cache_dir=INDEX_CACHE,
    )
    if not index.chunks:
        raise RuntimeError("Modelling documents produced no searchable evidence chunks")

    print(
        f"Indexed {len(source_files)} Modelling documents into "
        f"{len(index.chunks)} evidence chunks."
    )
    print(f"Index cache: {INDEX_CACHE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
