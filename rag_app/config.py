from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    openai_api_key: str | None
    chat_model: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int

    @property
    def online(self) -> bool:
        return bool(self.openai_api_key)

    @classmethod
    def from_env(cls) -> Settings:
        _load_dotenv()
        return cls(
            data_dir=Path(os.getenv("RAG_DATA_DIR", ".rag-data")),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            chat_model=os.getenv("RAG_CHAT_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small"),
            chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "200")),
            chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "40")),
            top_k=int(os.getenv("RAG_TOP_K", "5")),
        )
