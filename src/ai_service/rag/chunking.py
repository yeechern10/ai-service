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
# Lettered policy items: "a) ..." or "(a) ..." (lowercase only, so a sentence
# starting "(For Buyers ...)" is not an item). Roman numerals stay unsplit.
ITEM_RE = re.compile(r"^\(?([a-z])\)\s+(?=\S)")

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


def _explode_items(body: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split a clause body into framing lines and lettered items.

    Items may be one-per-block or consecutive lines inside a single block
    ("a) ...\\nb) ..."). A non-item line starting a NEW block after items have
    begun closes the list (that's how 2.1's trailing Malaysia note and
    footnotes land in framing, not glued to item l).
    """
    framing: list[str] = []
    items: list[tuple[str, str]] = []
    current: tuple[str, list[str]] | None = None
    for block in body:
        for i, line in enumerate(block.splitlines()):
            m = ITEM_RE.match(line)
            if m:
                if current:
                    items.append((current[0], "\n".join(current[1])))
                current = (m.group(1), [line])
            elif current is not None and i > 0:
                current[1].append(line)  # continuation line within the item's block
            elif current is not None:
                items.append((current[0], "\n".join(current[1])))
                current = None
                framing.append(line)
            else:
                framing.append(line)
    if current:
        items.append((current[0], "\n".join(current[1])))
    return framing, items


def _clause_chunks(
    doc_id: str, doc_title: str, clause_no: str, section_title: str, body: list[str]
) -> list[PolicyChunk]:
    """Chunk one clause.

    If the clause contains a lettered item list (clause 2.1's a)-l), section 7's
    (a)-(c), ...), each item becomes its own chunk — prefixed with the clause's
    framing sentence and cited as 2.1(b), 7(a), ... — because those items are
    the unit a retrieval query actually asks about. Clause-level framing text
    (intro, footnotes, qualifiers) goes into a separate chunk. Other clauses use
    paragraph splitting bounded by MAX_CHUNK_CHARS.
    """
    framing, items = _explode_items(body)

    def make(clause_label: str, idx: int, blocks: list[str]) -> PolicyChunk:
        content = f"{doc_title} — Clause {clause_label}: " + "\n".join(blocks)
        return PolicyChunk(
            doc_id=doc_id,
            clause_no=clause_label,
            section_title=section_title,
            chunk_idx=idx,
            content=content,
            content_hash=hashlib.sha256(content.encode()).hexdigest(),
        )

    if len(items) >= 2:
        intro_line = framing[0].splitlines()[0][:_INTRO_MAX] if framing else ""
        chunks: list[PolicyChunk] = []
        idx = 0
        if framing:
            chunks.append(make(clause_no, idx, framing))
            idx += 1
        for letter, block in items:
            blocks = [f"{intro_line} …", block] if intro_line else [block]
            chunks.append(make(f"{clause_no}({letter})", idx, blocks))
            idx += 1
        return chunks

    prefix = f"{doc_title} — Clause {clause_no}: "
    intro = body[0].splitlines()[0][:_INTRO_MAX]
    budget = MAX_CHUNK_CHARS - len(prefix)
    parts = _split_oversized(body, budget, intro)
    chunks = []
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
        chunks.extend(_clause_chunks(doc_id, doc_title, clause_no, section_title, body))
    return chunks
