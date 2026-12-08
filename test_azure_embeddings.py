"""Run directly to check Azure embeddings without Docling or FAISS."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AzureOpenAI
from typing import Any, Sequence

class AzureEmbeddingService:
    def __init__(self, client: Any, deployment_name: str) -> None:
        self.client = client
        self.deployment_name = deployment_name

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        embeddings = [
            list(item.embedding)
            for item in sorted(
                self.client.embeddings.create(
                    model=self.deployment_name,
                    input=list(texts),
                ).data,
                key=lambda item: item.index,
            )
        ]
        
        return embeddings

def main() -> int:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    required = (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_DEPLOYMENT_EMBEDDINGS",
    )
    settings = {name: os.environ.get(name, "").strip() for name in required}
    missing = [name for name, value in settings.items() if not value]
    if missing:
        print(f"Missing settings: {', '.join(missing)}", file=sys.stderr)
        return 1

    embeddings = AzureEmbeddingService(
        client=AzureOpenAI(
            api_key=settings["AZURE_OPENAI_API_KEY"],
            azure_endpoint=settings["AZURE_OPENAI_ENDPOINT"],
            api_version=settings["AZURE_OPENAI_API_VERSION"],
        ),
        deployment_name=settings["AZURE_OPENAI_DEPLOYMENT_EMBEDDINGS"],
    )
    result = embeddings.embed(["test"])
    print(f"Embedding result for 'test': {result}")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
