from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Plus


SUPPORTED_SUFFIXES = {".docx", ".pdf"}
EMBEDDING_BATCH_SIZE = 16
MAX_RATE_LIMIT_RETRIES = 8
OCR_PATH = "/providers/mistral/azure/ocr"
OCR_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "ocr"

log = logging.getLogger("agentic_piping.index")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False
INDEX_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EvidenceChunk:
    source: str
    locator: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source} ({self.locator})"


@dataclass(frozen=True)
class RankedEvidence:
    chunk: EvidenceChunk
    score: float


class AzureEmbeddingService:
    def __init__(self, client: Any, deployment_name: str) -> None:
        self.client = client
        self.deployment_name = deployment_name

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        texts = list(texts)
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start : start + EMBEDDING_BATCH_SIZE]
            response = self._create_with_retry(batch)
            embeddings.extend(
                list(item.embedding)
                for item in sorted(response.data, key=lambda item: item.index)
            )
        return embeddings

    def _create_with_retry(self, batch: list[str]) -> Any:
        from openai import RateLimitError

        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            try:
                return self.client.embeddings.create(
                    model=self.deployment_name,
                    input=batch,
                )
            except RateLimitError as error:
                if attempt == MAX_RATE_LIMIT_RETRIES:
                    raise
                wait = _retry_after_seconds(error) or min(60.0, 5.0 * 2**attempt)
                log.warning("Embedding rate limit hit; retrying in %.0fs", wait)
                time.sleep(wait)
        raise AssertionError("unreachable")


class EvidenceIndex:
    def __init__(
        self,
        chunks: Iterable[EvidenceChunk],
        *,
        vector_index: Any | None = None,
        embed_query: Callable[[str], Sequence[float]] | None = None,
    ) -> None:
        self.chunks = tuple(chunks)
        self._tokenized = [_tokens(chunk.text) for chunk in self.chunks]
        self._index = (
            BM25Plus(self._tokenized)
            if self._tokenized and any(self._tokenized)
            else None
        )
        self._vector_index = vector_index
        self._embed_query = embed_query
        if vector_index is not None and vector_index.ntotal != len(self.chunks):
            raise ValueError("FAISS vector count does not match the evidence metadata")

    def search_vector(self, query: str, *, limit: int = 6) -> tuple[RankedEvidence, ...]:
        """FAISS-only search; the score is the cosine similarity (1.0 = identical direction)."""
        if self._vector_index is None or self._embed_query is None:
            raise RuntimeError("This index has no FAISS vectors")
        if not query.strip() or limit <= 0:
            return ()
        vector = np.asarray([self._embed_query(query)], dtype=np.float32)
        if vector.shape[1] != self._vector_index.d:
            raise ValueError("Query embedding dimension does not match the FAISS index")
        faiss.normalize_L2(vector)
        scores, indices = self._vector_index.search(vector, min(limit, len(self.chunks)))
        return tuple(
            RankedEvidence(self.chunks[int(index)], float(score))
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        )

    def search(
        self, query: str, limit: int = 6, mode: str = "hybrid"
    ) -> tuple[RankedEvidence, ...]:
        """mode: 'hybrid' (FAISS + BM25), 'vector' (FAISS only) or 'bm25' (keywords only)."""
        if mode not in ("hybrid", "vector", "bm25"):
            raise ValueError(f"Unknown search mode: {mode}")
        query_tokens = _tokens(query)
        if not query_tokens or not self.chunks or limit <= 0:
            return ()

        ranks: dict[int, float] = {}
        #if self._index is not None and mode != "vector":
        #    scores = self._index.get_scores(query_tokens)
        #    lexical_ranking = sorted(
        #        (
        #            (index, score)
        #            for index, score in enumerate(scores)
        #            if score > 0
        #            and set(query_tokens).intersection(self._tokenized[index])
        #        ),
        #        key=lambda item: item[1],
        #        reverse=True,
        #    )
        #    _add_reciprocal_ranks(ranks, [index for index, _ in lexical_ranking])

        if self._vector_index is not None and self._embed_query is not None and mode != "bm25":
            vector = np.asarray([self._embed_query(query)], dtype=np.float32)
            if vector.shape[1] != self._vector_index.d:
                raise ValueError("Query embedding dimension does not match the FAISS index")
            faiss.normalize_L2(vector)
            result_count = min(max(limit * 4, limit), len(self.chunks))
            _, indices = self._vector_index.search(vector, result_count)
            vector_ranking = [int(index) for index in indices[0] if index >= 0]
            _add_reciprocal_ranks(ranks, vector_ranking)

        ranked = sorted(ranks.items(), key=lambda item: item[1], reverse=True)
        return tuple(
            RankedEvidence(self.chunks[index], score)
            for index, score in ranked[:limit]
        )


def build_evidence_index(
    roots: Mapping[str, str | Path],
    *,
    workspace_root: str | Path,
    embeddings: AzureEmbeddingService,
    cache_dir: str | Path,
    chunk_words: int = 350,
    chunk_overlap: int = 50,
    allow_build: bool = True,
) -> EvidenceIndex:
    if chunk_words <= 0 or not 0 <= chunk_overlap < chunk_words:
        raise ValueError("chunk_words must be positive and larger than chunk_overlap")

    workspace = Path(workspace_root).resolve()
    cache_directory = Path(cache_dir)
    cache_directory.mkdir(parents=True, exist_ok=True)
    source_files: list[tuple[str, Path]] = []
    for root_name, root_value in roots.items():
        root = Path(root_value)
        if not root.is_dir():
            raise ValueError(f"Evidence directory does not exist: {root}")
        for source_path in sorted(root.rglob("*")):
            if source_path.is_file() and source_path.suffix.casefold() in SUPPORTED_SUFFIXES:
                source_files.append(
                    (_source_label(source_path, workspace, root_name), source_path)
                )

    log.info(
        "Building evidence index %s: %d source files",
        "+".join(roots),
        len(source_files),
    )
    started = time.monotonic()
    source_fingerprint = _source_fingerprint(source_files)
    log.info("Fingerprinted sources in %.1fs", time.monotonic() - started)
    if not source_files:
        log.warning("No PDF/DOCX files found; returning an empty index")
        return EvidenceIndex(())

    cache_key = hashlib.sha256("\0".join(roots.keys()).encode("utf-8")).hexdigest()[:16]
    index_path = cache_directory / f"{cache_key}.faiss"
    metadata_path = cache_directory / f"{cache_key}.json"
    cache_config = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "embedding_deployment": embeddings.deployment_name,
        "splitter": f"words-{chunk_words}-{chunk_overlap}",
        "ocr_model": os.environ.get("AZURE_CONTENT_UNDERSTANDING_MODEL") or None,
        "source_fingerprint": source_fingerprint,
    }
    cached = _load_cached_index(index_path, metadata_path, cache_config)
    if cached is not None:
        chunks, vector_index = cached
        log.info(
            "Cache hit (%s): loaded %d chunks in %.1fs",
            cache_key,
            len(chunks),
            time.monotonic() - started,
        )
        return EvidenceIndex(
            chunks,
            vector_index=vector_index,
            embed_query=lambda text: embeddings.embed([text])[0],
        )
    if not allow_build:
        raise RuntimeError(
            f"No up-to-date cached index for {'+'.join(roots)} (key {cache_key}). "
            f"Build it first with: python -m agentic_piping.index_{'+'.join(roots)}"
        )
    log.info("Cache miss (%s): extracting and embedding documents", cache_key)

    chunks: list[EvidenceChunk] = []
    for number, (source, source_path) in enumerate(source_files, start=1):
        before = len(chunks)
        file_started = time.monotonic()
        pages = _extract_pages(source_path)
        for page_label, text in pages:
            for part_number, part in enumerate(
                _split_words(text, chunk_words, chunk_overlap),
                start=1,
            ):
                locator = page_label if part_number == 1 else f"{page_label}, part {part_number}"
                chunks.append(EvidenceChunk(source, locator, part))
        if len(chunks) == before:
            log.warning("[%d/%d] %s: no text extracted", number, len(source_files), source)
        else:
            log.info(
                "[%d/%d] %s: %d pages -> %d chunks in %.1fs",
                number,
                len(source_files),
                source,
                len(pages),
                len(chunks) - before,
                time.monotonic() - file_started,
            )

    if not chunks:
        log.warning("No chunks produced; returning an empty index")
        return EvidenceIndex(())

    log.info("Embedding %d chunks (batch size %d)", len(chunks), EMBEDDING_BATCH_SIZE)
    embed_started = time.monotonic()
    vectors = np.asarray(
        embeddings.embed([chunk.text for chunk in chunks]),
        dtype=np.float32,
    )
    log.info("Embedding done in %.1fs", time.monotonic() - embed_started)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or vectors.shape[1] == 0:
        raise ValueError("Azure embeddings returned vectors with an invalid shape")
    if not np.isfinite(vectors).all():
        raise ValueError("Azure embeddings returned non-finite vector values")
    faiss.normalize_L2(vectors)
    vector_index = faiss.IndexFlatIP(vectors.shape[1])
    vector_index.add(vectors)
    _save_cached_index(
        index_path,
        metadata_path,
        cache_config,
        chunks,
        vector_index,
    )
    log.info(
        "Index built and cached: %d chunks, dim %d, %.1fs total",
        len(chunks),
        vectors.shape[1],
        time.monotonic() - started,
    )
    return EvidenceIndex(
        chunks,
        vector_index=vector_index,
        embed_query=lambda text: embeddings.embed([text])[0],
    )


def _load_cached_index(
    index_path: Path,
    metadata_path: Path,
    expected_config: Mapping[str, Any],
) -> tuple[tuple[EvidenceChunk, ...], Any] | None:
    if not index_path.is_file() or not metadata_path.is_file():
        return None

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if any(metadata.get(key) != value for key, value in expected_config.items()):
        return None
    if metadata.get("index_sha256") != _file_sha256(index_path):
        return None

    chunks = tuple(EvidenceChunk(**item) for item in metadata["chunks"])
    vector_index = faiss.read_index(str(index_path))
    if vector_index.ntotal != len(chunks):
        raise ValueError(f"FAISS index and metadata are inconsistent: {index_path}")
    return chunks, vector_index


def _save_cached_index(
    index_path: Path,
    metadata_path: Path,
    config: Mapping[str, Any],
    chunks: Sequence[EvidenceChunk],
    vector_index: Any,
) -> None:
    temporary_index = index_path.with_suffix(".faiss.tmp")
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    try:
        faiss.write_index(vector_index, str(temporary_index))
        metadata = {
            **config,
            "index_sha256": _file_sha256(temporary_index),
            "chunks": [
                {"source": chunk.source, "locator": chunk.locator, "text": chunk.text}
                for chunk in chunks
            ],
        }
        temporary_metadata.write_text(
            json.dumps(metadata, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_index.replace(index_path)
        temporary_metadata.replace(metadata_path)
    finally:
        temporary_index.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)


def _source_fingerprint(source_files: Sequence[tuple[str, Path]]) -> str:
    digest = hashlib.sha256()
    for source, path in source_files:
        digest.update(source.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as source_file:
            for block in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def _ocr_pdf(path: Path) -> list[tuple[str, str]]:
    """OCR a PDF without a text layer via Mistral OCR on Azure; results are cached per file."""
    endpoint = os.environ.get("AZURE_CONTENT_UNDERSTANDING_ENDPOINT")
    key = os.environ.get("AZURE_CONTENT_UNDERSTANDING_KEY")
    model = os.environ.get("AZURE_CONTENT_UNDERSTANDING_MODEL")
    if not (endpoint and key and model):
        return []

    cache_file = OCR_CACHE_DIR / f"{_file_sha256(path)}-{model}.json"
    if cache_file.is_file():
        pages = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        import httpx

        log.info("OCR (Mistral, %s): %s", model, path.name)
        document = base64.b64encode(path.read_bytes()).decode("ascii")
        response = httpx.post(
            endpoint.rstrip("/"),
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "document": {
                    "type": "document_url",
                    "document_url": f"data:application/pdf;base64,{document}",
                },
            },
            timeout=600,
        )
        response.raise_for_status()
        if response.text.strip() == "":
            return []
        pages = [
            {"index": page["index"], "markdown": page.get("markdown", "")}
            for page in response.json()["pages"]
        ]
        OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")

    return [
        (f"page {page['index'] + 1}", page["markdown"].strip())
        for page in pages
        if page["markdown"].strip()
    ]


def _retry_after_seconds(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    header = getattr(response, "headers", {}).get("retry-after") if response else None
    if header:
        try:
            return float(header) + 1.0
        except ValueError:
            pass
    match = re.search(r"retry after (\d+) second", str(error), re.IGNORECASE)
    return float(match.group(1)) + 1.0 if match else None


def _extract_pages(path: Path) -> list[tuple[str, str]]:
    """Return (locator, text) units: one per PDF page, one for a whole DOCX."""
    if path.suffix.casefold() == ".pdf":
        import fitz

        with fitz.open(path) as pdf:
            pages = [
                (f"page {number}", text)
                for number, page in enumerate(pdf, start=1)
                if (text := page.get_text("text").strip())
            ]
        return pages or _ocr_pdf(path)

    import docx

    document = docx.Document(str(path))
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    text = "\n".join(part for part in parts if part.strip())
    return [("document", text)] if text else []


def _split_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = size - overlap
    return [
        " ".join(words[start : start + size])
        for start in range(0, len(words), step)
        if start == 0 or start + overlap < len(words)
    ]


def _add_reciprocal_ranks(
    ranks: dict[int, float],
    ranking: Sequence[int],
) -> None:
    for rank, index in enumerate(ranking, start=1):
        ranks[index] = ranks.get(index, 0.0) + 1.0 / (60 + rank)


def _source_label(path: Path, workspace: Path, root_name: str) -> str:
    try:
        return path.resolve().relative_to(workspace).as_posix()
    except ValueError:
        return f"{root_name}/{path.name}"


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w.]+", text.casefold())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
