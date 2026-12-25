import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.schemas import AiRagCitation
from app.security import sanitize_and_detect_injection

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")

_APPROVED_FILENAMES: frozenset[str] = frozenset(
    {
        "TRAMS_A_to_Z_Project_Document.md",
        "TRAMS_API_Layer_And_Folder_Structure.md",
        "TRAMS_API_Module_Reference.md",
        "TRAMS_AI_ENTRY_PLAYBOOK.md",
        "AIDOCUMENT.md",
        "tablestructure.txt",
        "Developerfile.txt",
    }
)


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: int
    source_file: str
    section: str
    text: str
    term_counts: Counter[str]
    length: int


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _chunk_markdown_text(source_file: str, raw_text: str, max_chunk_chars: int = 1100) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    current_section = "Overview"
    buf: list[str] = []
    char_count = 0

    for line in raw_text.splitlines():
        heading_match = _HEADING_RE.match(line.strip())
        if heading_match:
            if buf:
                joined = "\n".join(buf).strip()
                if joined:
                    chunks.append((current_section, joined))
                buf = []
                char_count = 0
            current_section = heading_match.group(2).strip()[:120]
            continue

        buf.append(line)
        char_count += len(line) + 1
        if char_count >= max_chunk_chars:
            joined = "\n".join(buf).strip()
            if joined:
                chunks.append((current_section, joined))
            buf = []
            char_count = 0

    if buf:
        joined = "\n".join(buf).strip()
        if joined:
            chunks.append((current_section, joined))

    return chunks


class ApprovedRagStore:
    """In-memory BM25 retrieval index built strictly from approved TRAMS documentation files."""

    def __init__(self, docs_dir: Path | None = None) -> None:
        self._docs_dir = docs_dir
        self._chunks: list[DocumentChunk] = []
        self._doc_freq: Counter[str] = Counter()
        self._avg_len: float = 1.0
        if docs_dir is not None:
            self.load_directory(docs_dir)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def load_directory(self, docs_dir: Path) -> int:
        chunks: list[DocumentChunk] = []
        df: Counter[str] = Counter()
        if not docs_dir.exists() or not docs_dir.is_dir():
            self._chunks = []
            self._doc_freq = Counter()
            self._avg_len = 1.0
            return 0

        root_resolved = docs_dir.resolve()
        idx = 0
        for file_path in sorted(root_resolved.iterdir()):
            if not file_path.is_file():
                continue
            try:
                resolved = file_path.resolve()
                if not resolved.is_relative_to(root_resolved):
                    continue
            except OSError:
                continue

            if file_path.name not in _APPROVED_FILENAMES:
                continue

            try:
                raw_content = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            for section, text in _chunk_markdown_text(file_path.name, raw_content):
                sanitized = sanitize_and_detect_injection(text, max_chars=1400)
                if not sanitized.sanitized_text:
                    continue
                tokens = _tokenize(f"{section} {sanitized.sanitized_text}")
                if len(tokens) < 3:
                    continue
                counts = Counter(tokens)
                for tok in counts.keys():
                    df[tok] += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=idx,
                        source_file=file_path.name,
                        section=section,
                        text=sanitized.sanitized_text,
                        term_counts=counts,
                        length=len(tokens),
                    )
                )
                idx += 1

        self._chunks = chunks
        self._doc_freq = df
        self._avg_len = sum(c.length for c in chunks) / max(1, len(chunks))
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[AiRagCitation]:
        if not self._chunks or not query.strip():
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        n_docs = len(self._chunks)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, DocumentChunk]] = []

        for chunk in self._chunks:
            score = 0.0
            for q_tok in set(q_tokens):
                tf = chunk.term_counts.get(q_tok, 0)
                if tf == 0:
                    continue
                df = self._doc_freq.get(q_tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (chunk.length / max(1.0, self._avg_len)))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            AiRagCitation(
                source_file=chunk.source_file,
                section=chunk.section,
                snippet=chunk.text[:480],
                score=round(score, 3),
            )
            for score, chunk in scored[:top_k]
        ]
