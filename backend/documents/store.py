"""Uploaded documents (retrieval) and datasets (Python analysis).

Documents (.txt, .md, .pdf) are split into overlapping chunks and embedded
into a vector namespace; ``search`` returns the best-matching chunks with
their source and position so answers can cite them. Datasets (.csv) are
stored as files and exposed to the Python sandbox through
``load_dataset(name)``. Metadata for both lives in the relational database.
"""

from __future__ import annotations

import csv
import io
import os
import re
import threading
import uuid
from itertools import chain, zip_longest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.agent.understanding.table_query import date_layout
from backend.config.paths import data_path
from backend.database.db import DatabaseRepository
from backend.documents.relevance import answers_question, passage_parts, split_sentences
from backend.memory.memory import VectorBackend, VectorStore

DOCUMENT_TYPES = {".txt": "text/plain", ".md": "text/markdown", ".pdf": "application/pdf"}
DATASET_TYPES = {".csv": "text/csv"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_DATASET_ROWS = 50_000
MAX_CATEGORY_VALUES = 50
MAX_NUMERIC_LEVELS = 12
CHUNK_CHARS = 600
CHUNK_OVERLAP = 120


class DocumentError(ValueError):
    pass


def dataset_name(filename: str) -> str:
    stem = Path(filename).stem.lower()
    name = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    if not name:
        raise DocumentError("Dataset file name must contain letters or digits.")
    return name[:60]


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Section-aware chunks: split at Markdown headings / PDF page markers, then by size.

    Every chunk is prefixed with "<title> > <section>" so a passage keeps its
    context when retrieved on its own.
    """
    lines = text.splitlines()
    title = next((line.lstrip("# ").strip() for line in lines if line.startswith("# ")), "")
    sections: List[Tuple[str, str]] = []
    heading: str = ""
    body: List[str] = []
    for line in lines:
        if re.match(r"^#{1,6}\s+\S", line) or re.match(r"^\[page \d+\]$", line.strip()):
            if any(part.strip() for part in body):
                sections.append((heading, "\n".join(body)))
            heading, body = line.strip().lstrip("#[ ").rstrip("] ").strip(), []
        else:
            body.append(line)
    if any(part.strip() for part in body):
        sections.append((heading, "\n".join(body)))

    chunks: List[str] = []
    for section_heading, section_body in sections:
        if section_heading and section_heading != title:
            prefix = f"{title} > {section_heading}" if title else section_heading
        else:
            prefix = title
        paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", section_body) if p.strip()]

        def emit(passage: str, prefix: str = prefix) -> None:
            chunks.append(f"{prefix}\n{passage}" if prefix else passage)

        current = ""
        for paragraph in paragraphs:
            while len(paragraph) > size:
                cut = paragraph.rfind(". ", 0, size)
                cut = cut + 1 if cut > size // 2 else size
                piece, paragraph = paragraph[:cut].strip(), paragraph[cut:].strip()
                if current:
                    emit(current)
                    current = ""
                emit(piece)
            if current and len(current) + len(paragraph) + 2 > size:
                emit(current)
                tail = current[-overlap:] if overlap else ""
                current = f"{tail}\n\n{paragraph}" if tail else paragraph
            else:
                current = f"{current}\n\n{paragraph}" if current else paragraph
        if current:
            emit(current)
    return chunks


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(f"[page {number}]\n{text}" for number, text in enumerate(pages, start=1) if text)


class DocumentStore:
    def __init__(self, base_dir: Optional[str] = None, vectors: Optional[VectorBackend] = None):
        self.base_dir = Path(base_dir or data_path("documents"))
        self.files_dir = self.base_dir / "files"
        self.datasets_dir = self.base_dir / "datasets"
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        if vectors is None:
            vector_url = os.getenv("VECTOR_DATABASE_URL")
            if vector_url:
                from backend.memory.pgvector_store import PostgresVectorStore

                vectors = PostgresVectorStore("documents", vector_url)
            else:
                vectors = VectorStore(filepath=str(self.base_dir / "chunks.json"))
        self.vectors = vectors
        self._lock = threading.RLock()
        self._examples: Tuple[Any, Dict[str, List[str]]] = (None, {})  # (document ids, example questions)
        self._embed: Any = None  # the passage checker's embedding cache, made on first use

    # ── Ingestion ─────────────────────────────────────────────────────────
    def ingest(self, filename: str, data: bytes) -> Dict[str, Any]:
        suffix = Path(filename).suffix.lower()
        if len(data) > MAX_UPLOAD_BYTES:
            raise DocumentError("File exceeds the 5 MB upload limit.")
        if not data:
            raise DocumentError("File is empty.")
        if suffix in DATASET_TYPES:
            return self._ingest_dataset(filename, data)
        if suffix not in DOCUMENT_TYPES:
            raise DocumentError(f"Unsupported file type {suffix or '(none)'}; use .txt, .md, .pdf, or .csv.")
        text = _pdf_text(data) if suffix == ".pdf" else data.decode("utf-8", errors="replace")
        chunks = chunk_text(text)
        if not chunks:
            raise DocumentError("No extractable text was found in the file.")
        document_id = str(uuid.uuid4())
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[:120]
        with self._lock:
            (self.files_dir / f"{document_id}_{safe_name}").write_bytes(data)
            for index, chunk in enumerate(chunks):
                self.vectors.add(
                    chunk,
                    {"document_id": document_id, "document": safe_name, "chunk_index": index},
                    runtime_key=f"{document_id}:{index}",
                )
            return DatabaseRepository.add_document(
                {
                    "id": document_id,
                    "name": safe_name,
                    "kind": "document",
                    "media_type": DOCUMENT_TYPES[suffix],
                    "size_bytes": len(data),
                    "chunk_count": len(chunks),
                    "meta": {"characters": len(text)},
                }
            )

    def _ingest_dataset(self, filename: str, data: bytes) -> Dict[str, Any]:
        name = dataset_name(filename)
        text = data.decode("utf-8-sig", errors="replace")
        reader = csv.reader(io.StringIO(text))
        try:
            header = next(reader)
        except StopIteration as exc:
            raise DocumentError("CSV has no header row.") from exc
        columns = [column.strip() for column in header]
        if not columns or any(not column for column in columns) or len(set(columns)) != len(columns):
            raise DocumentError("CSV header must contain unique, non-empty column names.")
        rows = list(reader)
        if len(rows) > MAX_DATASET_ROWS:
            raise DocumentError(f"CSV exceeds {MAX_DATASET_ROWS} rows.")
        numeric = [
            column
            for index, column in enumerate(columns)
            if rows and all(_is_number(row[index]) for row in rows[:200] if index < len(row) and row[index].strip())
        ]
        with self._lock:
            existing = DatabaseRepository.find_document(name, "dataset")
            if existing:
                self.delete(existing["id"])
            document_id = str(uuid.uuid4())
            (self.datasets_dir / f"{name}.csv").write_text(text, encoding="utf-8")
            return DatabaseRepository.add_document(
                {
                    "id": document_id,
                    "name": name,
                    "kind": "dataset",
                    "media_type": "text/csv",
                    "size_bytes": len(data),
                    "chunk_count": 0,
                    "meta": {
                        "columns": columns,
                        "numeric_columns": numeric,
                        "rows": len(rows),
                        **profile_columns(columns, rows, numeric),
                    },
                }
            )

    # ── Queries ───────────────────────────────────────────────────────────
    def list(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        return DatabaseRepository.list_documents(kind)

    def delete(self, document_id: str) -> bool:
        record = DatabaseRepository.get_document(document_id)
        if record is None:
            return False
        with self._lock:
            if record["kind"] == "dataset":
                (self.datasets_dir / f"{record['name']}.csv").unlink(missing_ok=True)
            else:
                self.vectors.delete_where("document_id", document_id)
                for path in self.files_dir.glob(f"{document_id}_*"):
                    path.unlink(missing_ok=True)
            return DatabaseRepository.delete_document(document_id)

    def search(self, query: str, top_k: int = 4, document: Optional[str] = None) -> List[Dict[str, Any]]:
        candidates = self.vectors.search(query, top_k=top_k * 4 if document else top_k)
        matches = []
        for item in candidates:
            meta = item.get("metadata", {})
            if document and document.lower() not in str(meta.get("document", "")).lower():
                continue
            matches.append(
                {
                    "document": meta.get("document", ""),
                    "document_id": meta.get("document_id", ""),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "text": item.get("text", ""),
                    "score": round(float(item.get("similarity", 0.0)), 4),
                }
            )
        matches = matches[:top_k]
        self._attach_best_sentences(query, matches)
        return matches

    def _attach_best_sentences(self, query: str, matches: List[Dict[str, Any]]) -> None:
        """Add each passage's best sentence, its similarity, and how likely the passage answers the query."""
        encoder = getattr(self.vectors, "encoder", None)
        if encoder is None or not matches:
            return
        from ml.answerability.model import Embedder, score_passages

        if self._embed is None or self._embed.encoder is not encoder:
            self._embed = Embedder(encoder)
        vector = self._embed([query])[0]
        scored = score_passages(query, matches, self._embed)
        for match, (probability, answers, best) in zip(matches, scored, strict=True):
            sentences = split_sentences(passage_parts(match["text"])[2])
            if sentences:
                match["sentence_score"] = round(float(max(self._embed(sentences) @ vector)), 4)
            match["sentence"] = best
            match["answer_score"] = round(probability, 4)
            match["answers"] = answers

    def catalog(self) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
        """What the tables contain (by dataset name) and the names of the documents."""
        keys = ("columns", "numeric_columns", "categories", "levels", "dates", "identifier")
        datasets: Dict[str, Dict[str, Any]] = {}
        names: List[str] = []
        for record in self.list():
            if record["kind"] == "dataset":
                meta = self.dataset_meta(record)
                datasets[record["name"]] = {key: meta.get(key) for key in keys}
            else:
                names.append(record["name"])
        return datasets, names

    def example_questions(self, document: Optional[str] = None, limit: int = 4) -> List[str]:
        """Questions the documents answer, from their section headings, for suggestions."""
        key = tuple(sorted(record["id"] for record in self.list("document")))
        if self._examples[0] != key:
            self._examples = (key, self._find_example_questions(limit) if key else {})
        found = self._examples[1]
        if document is not None:
            return found.get(document, [])
        # One from each document in turn, so every file is represented.
        return [q for q in chain.from_iterable(zip_longest(*found.values())) if q][:limit]

    def _find_example_questions(self, limit: int) -> Dict[str, List[str]]:
        found: Dict[str, List[str]] = {}
        for item in self.vectors.documents[:200]:
            name = str((item.get("metadata") or {}).get("document", ""))
            title, head, _ = passage_parts(item.get("text", ""))
            section = head.rpartition(" > ")[2] if " > " in head else ""
            questions = found.setdefault(name, [])
            if not 3 < len(section) <= 60 or len(questions) >= limit:
                continue
            if section.split()[0] not in title.split():
                section = section[:1].lower() + section[1:]
            question = section[:1].upper() + section[1:] if section.endswith("?") else f"Tell me about {section}"
            if question not in questions and answers_question(question, self.search(question, top_k=3)):
                questions.append(question)
        return found

    def has_documents(self) -> bool:
        return bool(DatabaseRepository.list_documents("document"))

    def dataset_text(self, name: str) -> Optional[str]:
        path = self.datasets_dir / f"{dataset_name(name)}.csv"
        return path.read_text(encoding="utf-8") if path.exists() else None

    def dataset_meta(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """A dataset's metadata, profiling the file for records stored before profiles existed."""
        meta = dict(record.get("meta") or {})
        if any(key not in meta for key in ("categories", "levels", "dates")):
            text = self.dataset_text(record["name"])
            if text is not None:
                rows = list(csv.reader(io.StringIO(text)))[1:]
                meta.update(profile_columns(meta.get("columns", []), rows, meta.get("numeric_columns", [])))
        return meta


def profile_columns(columns: List[str], rows: List[List[str]], numeric: List[str]) -> Dict[str, Any]:
    """Distinct values of low-cardinality text columns, and the column that identifies rows.

    The argument builder uses these to turn "revenue from the North region"
    into a row filter instead of silently ignoring the qualifier.
    """
    categories: Dict[str, List[str]] = {}
    levels: Dict[str, List[float]] = {}
    dates: Dict[str, str] = {}
    identifier: Optional[str] = None
    for index, column in enumerate(columns):
        if column in numeric:
            # Few distinct values ("semester": 3, 5) make "semester 3" a meaningful filter.
            cells = (row[index].strip() for row in rows if index < len(row))
            numbers = {float(cell) for cell in cells if cell and _is_number(cell)}
            if len(numbers) <= MAX_NUMERIC_LEVELS:
                levels[column] = sorted(numbers)
            continue
        values = [row[index].strip() for row in rows if index < len(row) and row[index].strip()]
        layout = date_layout(values)
        if layout:  # a date names a day, not a category or a row
            dates[column] = layout
            continue
        distinct = sorted(set(values))
        if identifier is None and values and len(distinct) == len(values):
            identifier = column
        if len(distinct) <= MAX_CATEGORY_VALUES:
            categories[column] = distinct
    return {"categories": categories, "levels": levels, "dates": dates, "identifier": identifier}


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False
