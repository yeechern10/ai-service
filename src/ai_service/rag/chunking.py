"""Clause-aware chunking for section-numbered policy documents (SRC-001).

The Shopee policy is structured as "1. Section title" headers with "1.1 ..."
sub-clauses, lettered items (a)-l)) and nested roman numerals inside clauses.
Chunks never split a lettered item away from its parent clause's numbering:
- One chunk per sub-clause where possible; oversized clauses split on paragraph
  boundaries, and continuation chunks repeat the clause's intro sentence so the
  framing ("Buyer may ONLY apply in the following circumstances") survives.
- Every chunk is prefixed with "...Policy - Clause X.Y:" so retrieved text is
  self-contained and carries its own citation.

Pure module: no DB, no network. Deterministic output for a given input text.
"""

import hashlib
import re
from dataclasses import dataclass

SECTION_RE = re.compile(r"^(\d{1,2})\.\s+(\S.*)$")
CLAUSE_RE = re.compile(r"^(\d{1,2}\.\d{1,2})(?:\s+(.*))?$", re.DOTALL)
LAST_UPDATED_RE = re.compile(r"^last updated\s*:", re.IGNORECASE)

MAX_CHUNK_CHARS = 1500
_INTRO_MAX = 200

# The source PDF extract contains form feeds and non-breaking space variants.
_NORMALIZE_MAP = ((chr(0x0C), chr(10)), (chr(0xA0), chr(32)), (chr(0x2009), chr(32)), (chr(0x202F), chr(32)))


@dataclass(frozen=True)
class PolicyChunk:
    doc_id: str
    clause_no: str
    section_title: str
    chunk_idx: int
    content: str
    content_hash: str


def _normalize(text: str) -> str:
    for ch, replacement in _NORMALIZE_MAP:
        text = text.replace(ch, replacement)
    return text


def _paragraph_blocks(text: str) -> list[str]:
    """Split into paragraph blocks on blank lines; join wrapped lines within a block."""
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(stripped)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_oversized(body_blocks: list[str], budget: int, intro: str | None) -> list[list[str]]:
    """Group paragraph blocks into parts that each fit `budget` chars.

    Continuation parts are charged for repeating `intro` (with an ellipsis marker)
    so each part keeps the clause's framing sentence.
    """
    parts: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    for block in body_blocks:
        if current and current_len + len(block) + 1 > budget:
            parts.append(current)
            current, current_len = [], 0
        if not current and parts and intro:
            # continuation part: reserve space for the repeated intro
            current_len = len(intro) + 3
        if len(block) > budget:  # single oversized paragraph: hard-wrap it
            for i in range(0, len(block), budget):
                piece = block[i : i + budget]
                if current and current_len + len(piece) + 1 > budget:
                    parts.append(current)
                    current, current_len = [], 0
                current.append(piece)
                current_len += len(piece) + 1
            continue
        current.append(block)
        current_len += len(block) + 1
    if current:
        parts.append(current)
    return parts


def parse_policy(text: str, *, doc_id: str, doc_title: str) -> list[PolicyChunk]:
    """Parse a section-numbered policy document into retrievable chunks."""
    blocks = _paragraph_blocks(_normalize(text))

    # clause_no -> (section_title, body_blocks), in document order
    clauses: list[tuple[str, str, list[str]]] = []
    current_clause: str | None = None
    current_title = ""
    for block in blocks:
        if LAST_UPDATED_RE.match(block):
            continue  # document metadata, not policy content
        clause_match = CLAUSE_RE.match(block)
        section_match = SECTION_RE.match(block)
        if clause_match:
            current_clause = clause_match.group(1)
            body = (clause_match.group(2) or "").strip()
            clauses.append((current_clause, current_title, [body] if body else []))
        elif section_match:
            current_clause = section_match.group(1)
            current_title = section_match.group(2).strip()
            clauses.append((current_clause, current_title, []))
        elif current_clause is not None:
            clauses[-1][2].append(block)

    chunks: list[PolicyChunk] = []
    for clause_no, section_title, body in clauses:
        body = [b for b in body if b]
        if not body:
            continue  # header-only section (its sub-clauses carry the content)
        prefix = f"{doc_title} — Clause {clause_no}: "
        intro = body[0].splitlines()[0][:_INTRO_MAX]
        budget = MAX_CHUNK_CHARS - len(prefix)
        parts = _split_oversized(body, budget, intro)
        for idx, part_blocks in enumerate(parts):
            if idx > 0 and part_blocks[0] != intro:
                part_blocks = [intro.rstrip(".") + " …", *part_blocks]
            content = prefix + "\n".join(part_blocks)
            chunks.append(
                PolicyChunk(
                    doc_id=doc_id,
                    clause_no=clause_no,
                    section_title=section_title,
                    chunk_idx=idx,
                    content=content,
                    content_hash=hashlib.sha256(content.encode()).hexdigest(),
                )
            )
    return chunks
