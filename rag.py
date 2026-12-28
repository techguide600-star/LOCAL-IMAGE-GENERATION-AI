"""Offline document ingestion, chunking, and hybrid RAG retrieval engine."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SUPPORTED_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".tsv",
    ".json",
    ".log",
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".html",
    ".css",
    ".yaml",
    ".yml",
    ".xml",
    ".ini",
    ".cfg",
    ".toml",
    ".sql",
    ".java",
    ".kt",
    ".dart",
    ".c",
    ".cpp",
    ".h",
    ".rs",
    ".go",
    ".sh",
    ".ps1",
    ".bat",
}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | {".pdf", ".docx"}
IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".idea",
    ".gradle",
    "build",
    "dist",
}


@dataclass
class RetrievalChunk:
    doc_id: int
    filename: str
    source_path: str
    chunk_index: int
    content: str
    score: float


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from supported local documents."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[Page {idx}]\n{text}")
        return "\n\n".join(pages)

    if ext == ".docx":
        from docx import Document

        doc = Document(str(file_path))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)

    if ext in SUPPORTED_TEXT_EXTENSIONS:
        return file_path.read_text(encoding="utf-8", errors="replace")

    raise ValueError(f"Unsupported file format: {ext}")


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 180) -> list[str]:
    """Split text into overlapping chunks along natural boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            split_at = max(
                cleaned.rfind("\n\n", start + chunk_size // 2, end),
                cleaned.rfind("\n", start + chunk_size // 2, end),
                cleaned.rfind(". ", start + chunk_size // 2, end),
                cleaned.rfind(" ", start + chunk_size // 2, end),
            )
            if split_at > start:
                end = split_at + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        start = max(end - overlap, start + 1)
    return chunks


class LocalKnowledgeBase:
    """SQLite-backed offline document store with hybrid embedding + TF-IDF search."""

    def __init__(
        self,
        db_path: Path,
        ollama_url: str = "http://127.0.0.1:11434",
        embed_model: str = "nomic-embed-text",
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ollama_url = ollama_url.rstrip("/")
        self.embed_model = embed_model
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    source_path TEXT NOT NULL UNIQUE,
                    file_hash TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    embed_model TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT
                );
                """
            )

    async def _embed_texts(self, texts: list[str]) -> tuple[list[list[float]] | None, str | None]:
        """Generate vector embeddings via local Ollama server; returns None if unavailable."""
        if not texts:
            return [], None
        import socket
        from urllib.parse import urlparse

        parsed = urlparse(self.ollama_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 11434
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.08)
                if sock.connect_ex((host, port)) != 0:
                    return None, None
        except Exception:
            return None, None

        embeddings: list[list[float]] = []
        batch_size = 24
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=1.0)) as client:
                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    resp = await client.post(
                        f"{self.ollama_url}/api/embed",
                        json={"model": self.embed_model, "input": batch},
                    )
                    if resp.status_code != 200:
                        return None, None
                    data = resp.json()
                    batch_vecs = data.get("embeddings")
                    if not batch_vecs or len(batch_vecs) != len(batch):
                        return None, None
                    embeddings.extend(batch_vecs)
            return embeddings, self.embed_model
        except Exception:
            return None, None

    async def index_file(self, file_path: Path, display_name: str | None = None) -> dict[str, Any]:
        """Extract, chunk, embed, and save a local file into the knowledge base."""
        resolved = str(file_path.resolve())
        filename = display_name or file_path.name
        raw_bytes = file_path.read_bytes()
        file_hash = hashlib.sha256(raw_bytes).hexdigest()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, file_hash, chunk_count FROM documents WHERE source_path = ?",
                (resolved,),
            ).fetchone()
            if existing and existing["file_hash"] == file_hash:
                return {
                    "id": existing["id"],
                    "filename": filename,
                    "status": "unchanged",
                    "chunks": existing["chunk_count"],
                }

        text = extract_text_from_file(file_path)
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError(f"No readable text found in '{filename}'.")

        vectors, used_embed_model = await self._embed_texts(chunks)

        with self._connect() as conn:
            if existing:
                conn.execute("DELETE FROM documents WHERE id = ?", (existing["id"],))
            cur = conn.execute(
                """
                INSERT INTO documents (filename, source_path, file_hash, char_count, chunk_count, embed_model)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (filename, resolved, file_hash, len(text), len(chunks), used_embed_model),
            )
            doc_id = cur.lastrowid
            rows = []
            for idx, chunk in enumerate(chunks):
                vec_json = json.dumps(vectors[idx]) if vectors is not None else None
                rows.append((doc_id, idx, chunk, vec_json))
            conn.executemany(
                "INSERT INTO chunks (doc_id, chunk_index, content, embedding) VALUES (?, ?, ?, ?)",
                rows,
            )

        return {
            "id": doc_id,
            "filename": filename,
            "status": "indexed",
            "chunks": len(chunks),
            "semantic": used_embed_model is not None,
        }

    async def index_folder(self, folder_path: Path, max_files: int = 200) -> dict[str, Any]:
        """Recursively index supported files inside a local folder (ChatRTX style)."""
        if not folder_path.exists() or not folder_path.is_dir():
            raise ValueError(f"Folder not found: {folder_path}")

        indexed: list[dict[str, Any]] = []
        skipped: list[str] = []
        errors: list[dict[str, str]] = []
        count = 0

        for root, dirs, files in os.walk(folder_path):
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".")]
            for name in sorted(files):
                fpath = Path(root) / name
                if fpath.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                if fpath.stat().st_size > 25 * 1024 * 1024:
                    skipped.append(f"{fpath.name} (>25 MB)")
                    continue
                if count >= max_files:
                    skipped.append(f"Reached {max_files}-file limit per folder scan")
                    return {"indexed": indexed, "skipped": skipped, "errors": errors}
                count += 1
                try:
                    rel = str(fpath.relative_to(folder_path))
                    res = await self.index_file(fpath, display_name=rel)
                    indexed.append(res)
                except Exception as exc:
                    errors.append({"file": str(fpath), "error": str(exc)})

        return {"indexed": indexed, "skipped": skipped, "errors": errors}

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, filename, source_path, char_count, chunk_count, embed_model, created_at
                FROM documents
                ORDER BY id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, doc_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM documents")

    async def search(self, query: str, top_k: int = 5, min_score: float = 0.12) -> list[RetrievalChunk]:
        """Hybrid vector + TF-IDF retrieval completely offline."""
        if not query.strip():
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.doc_id, d.filename, d.source_path, c.chunk_index, c.content, c.embedding
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                """
            ).fetchall()

        if not rows:
            return []

        contents = [r["content"] for r in rows]

        # 1. Lexical TF-IDF scores (always works offline with zero external deps)
        try:
            vectorizer = TfidfVectorizer(stop_words="english", max_features=12000)
            tfidf_matrix = vectorizer.fit_transform(contents + [query])
            lexical_scores = cosine_similarity(tfidf_matrix[-1:], tfidf_matrix[:-1]).flatten()
        except ValueError:
            lexical_scores = np.zeros(len(rows), dtype=np.float32)

        # 2. Semantic embedding cosine similarity via local Ollama (if available)
        semantic_scores = np.zeros(len(rows), dtype=np.float32)
        has_semantic = False
        embedded_indices = [i for i, r in enumerate(rows) if r["embedding"]]
        if embedded_indices:
            q_vecs, _ = await self._embed_texts([query])
            if q_vecs and len(q_vecs) == 1:
                q_vec = np.asarray(q_vecs[0], dtype=np.float32)
                q_norm = np.linalg.norm(q_vec)
                if q_norm > 0:
                    q_vec = q_vec / q_norm
                    for idx in embedded_indices:
                        vec = np.asarray(json.loads(rows[idx]["embedding"]), dtype=np.float32)
                        if vec.shape == q_vec.shape:
                            v_norm = np.linalg.norm(vec)
                            if v_norm > 0:
                                sim = float(np.dot(vec / v_norm, q_vec))
                                semantic_scores[idx] = max(0.0, sim)
                                has_semantic = True

        if has_semantic:
            combined = 0.72 * semantic_scores + 0.28 * lexical_scores
        else:
            combined = lexical_scores

        ranked_indices = np.argsort(-combined)
        results: list[RetrievalChunk] = []
        for idx in ranked_indices[:top_k]:
            score = float(combined[idx])
            if score < min_score:
                continue
            r = rows[int(idx)]
            results.append(
                RetrievalChunk(
                    doc_id=r["doc_id"],
                    filename=r["filename"],
                    source_path=r["source_path"],
                    chunk_index=r["chunk_index"],
                    content=r["content"],
                    score=round(score, 4),
                )
            )
        return results
