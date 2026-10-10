"""PostgreSQL/pgvector backend implementing the local VectorStore interface."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    insert,
    select,
    text,
)

from backend.config.settings import sqlalchemy_url
from backend.memory.memory import _get_sentence_encoder


class PostgresVectorStore:
    DIMENSIONS = 384  # all-MiniLM-L6-v2

    def __init__(self, namespace: str, database_url: str, model_name: str = "all-MiniLM-L6-v2"):
        self.namespace = namespace
        self.encoder = _get_sentence_encoder(model_name, device="cpu")
        self.engine = create_engine(sqlalchemy_url(database_url), pool_pre_ping=True)
        self.metadata = MetaData()
        self.table = Table(
            "darkrai_memory_vectors",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("namespace", String(32), nullable=False, index=True),
            Column("document_text", Text, nullable=False),
            Column("document_metadata", JSON, nullable=False),
            Column("runtime_key", String, nullable=True),
            Column("embedding", Vector(self.DIMENSIONS), nullable=False),
            Column("created_at", DateTime, nullable=False, default=datetime.utcnow),
            UniqueConstraint("namespace", "runtime_key", name="uq_darkrai_memory_runtime_key"),
        )
        if not re.fullmatch(r"[a-z_]+", namespace):
            raise ValueError(f"Invalid vector namespace: {namespace!r}")
        with self.engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            self.metadata.create_all(connection)
            # The first version built an IVFFlat index here, on an empty table: its
            # cluster centres came from no data, so recall drops once the table grows.
            # HNSW needs no training data. One partial index per namespace, because
            # every query filters on it and post-filtering a shared index loses results.
            connection.execute(text("DROP INDEX IF EXISTS ix_darkrai_memory_vectors_embedding"))
            connection.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS ix_darkrai_memory_vectors_{namespace}_hnsw "
                    "ON darkrai_memory_vectors USING hnsw (embedding vector_cosine_ops) "
                    f"WHERE namespace = '{namespace}'"
                )
            )

    @property
    def documents(self) -> List[Dict[str, Any]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(self.table.c.document_text, self.table.c.document_metadata)
                .where(self.table.c.namespace == self.namespace)
                .order_by(self.table.c.id)
            ).all()
        return [{"text": row.document_text, "metadata": row.document_metadata} for row in rows]

    def add(self, text_value: str, metadata: Dict[str, Any], runtime_key: str | None = None) -> None:
        if runtime_key:
            with self.engine.connect() as connection:
                existing = connection.execute(
                    select(self.table.c.id)
                    .where(
                        self.table.c.namespace == self.namespace,
                        self.table.c.runtime_key == runtime_key,
                    )
                    .limit(1)
                ).first()
            if existing:
                return
            metadata = {**metadata, "runtime_key": runtime_key}
        embedding = np.asarray(self.encoder.encode([text_value])[0], dtype=np.float32)
        if embedding.size != self.DIMENSIONS:
            raise ValueError(f"Expected {self.DIMENSIONS}-dimension embedding, got {embedding.size}")
        with self.engine.begin() as connection:
            connection.execute(
                insert(self.table).values(
                    namespace=self.namespace,
                    document_text=text_value,
                    document_metadata=metadata,
                    runtime_key=runtime_key,
                    embedding=embedding.tolist(),
                )
            )

    def delete_where(self, key: str, value: Any) -> int:
        with self.engine.begin() as connection:
            result = connection.execute(
                self.table.delete().where(
                    self.table.c.namespace == self.namespace,
                    self.table.c.document_metadata[key].as_string() == str(value),
                )
            )
        return int(result.rowcount or 0)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []
        embedding = np.asarray(self.encoder.encode([query])[0], dtype=np.float32)
        distance = self.table.c.embedding.cosine_distance(embedding.tolist()).label("distance")
        statement = (
            select(self.table.c.document_text, self.table.c.document_metadata, distance)
            .where(self.table.c.namespace == self.namespace)
            .order_by(distance)
            .limit(top_k)
        )
        with self.engine.connect() as connection:
            rows = connection.execute(statement).all()
        return [
            {
                "text": row.document_text,
                "metadata": row.document_metadata,
                "similarity": float(1.0 - row.distance),
            }
            for row in rows
        ]
