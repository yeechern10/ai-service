"""Clause-aware chunking for section-numbered policy documents (SRC-001 and the
other Shopee Malaysia policies in data/policies/).

The Shopee policy is structured as "1. Section title" headers with "1.1 ..."
sub-clauses, lettered items (a)-l)) and nested roman numerals inside clauses.
Chunks never split a lettered item away from its parent clause's numbering:
- One chunk per sub-clause where possible; oversized clauses split on paragraph
  boundaries, and continuation chunks repeat the clause's intro sentence so the
  framing ("Buyer may ONLY apply in the following circumstances") survives.
- Every chunk is prefixed with "...Policy - Clause X.Y:" so retrieved text is
  self-contained and carries its own citation.

Other layouts found across the Shopee Policies category are also handled:
- "SECTION 1: TITLE" headers and "1.1." clause numbers with a trailing dot.
- Flat numbered lists ("1. This service is offered by ...") where each number
  is a whole clause rather than a section title: the sentence is the content.
- Text before the first numbered block becomes clause "intro"; the document's
  own title line is dropped.
- Unnumbered group headings ("Eligibility", "(B) LIST OF ...") under which the
  numbering restarts: clause numbers are qualified ("B.1") so they stay unique.

Pure module: no DB, no network. Deterministic output for a given input text.
"""

import hashlib
import re
from dataclasses import dataclass

SECTION_RE = re.compile(r"^(\d{1,2})\.\s+(\S.*)$")
SECTION_WORD_RE = re.compile(r"^SECTION\s+(\d{1,2})\s*[:.\-\u2013]\s*(\S.*)$", re.IGNORECASE)
CLAUSE_RE = re.compile(r"^(\d{1,2}\.\d{1,2})\.?(?:\s+(.*))?$", re.DOTALL)
LAST_UPDATED_RE = re.compile(r"^(?:last\s+)?(?:updated|modified)\s*:", re.IGNORECASE)
# Unnumbered group heading: short, single line, no sentence punctuation. An
# optional "(A)" / "A." marker becomes the group's label.
GROUP_HEADING_RE = re.compile(r"^(?:\(?([A-Z])[.)]\s+)?([A-Z][^\n]{0,58}[^\s.:;,])$")
INTRO_CLAUSE = "intro"
# A numbered "title" this long, or ending in sentence punctuation, is clause
# text ("2. The Seller agrees that:"), not a heading.
_HEADING_MAX = 80
# Lettered policy items: "a) ..." or "(a) ..." (lowercase only, so a sentence
# starting "(For Buyers ...)" is not an item). Roman numerals stay unsplit.
ITEM_RE = re.compile(r"^\(?([a-z])\)\s+(?=\S)")
# Roman-numeral items "(i) ...", "(ii) ...": split like lettered items, but only
# in a clause with no real lettered list (SRC-001 nests romans inside a)-l)).
ROMAN_ITEM_RE = re.compile(r"^\(([ivxl]+)\)\s+(?=\S)")
_MULTI_ROMAN_RE = re.compile(r"^\((?:ii|iii|iv|vi|vii|viii|ix|xi|xii|xiii|xiv|xv)\)\s")
_NON_ROMAN_LETTER_RE = re.compile(r"^\(?[abdefghjk]\)\s")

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


def _explode_items(body: list[str]) -> tuple[list[str], list[tuple[str, str]], int, bool]:
    """Split a clause body into framing lines and lettered (or roman-numeral) items.

    Items may be one-per-block or consecutive lines inside a single block
    ("a) ...\\nb) ..."). A non-item line starting a NEW block after items have
    begun closes the list (that's how 2.1's trailing Malaysia note and
    footnotes land in framing, not glued to item l).

    Also returns how many framing lines come BEFORE the first item (the lead-in),
    and whether the items are roman-numeral ones.
    """
    lines = [line for block in body for line in block.splitlines()]
    roman = any(_MULTI_ROMAN_RE.match(x) for x in lines) and not any(
        _NON_ROMAN_LETTER_RE.match(x) for x in lines
    )
    item_re = ROMAN_ITEM_RE if roman else ITEM_RE
    framing: list[str] = []
    items: list[tuple[str, str]] = []
    current: tuple[str, list[str]] | None = None
    lead = 0
    for block in body:
        for i, line in enumerate(block.splitlines()):
            m = item_re.match(line)
            if m:
                if not items and current is None:
                    lead = len(framing)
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
    if not items and current is None:
        lead = len(framing)
    return framing, items, lead, roman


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
    framing, items, lead, roman = _explode_items(body)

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
        # Lead-in repeated on each item: the text introducing the list. A roman
        # list with no lead-in (SRC-005 clause 2) borrows the section title.
        intro_source = framing[0] if lead else section_title if roman else ""
        intro_line = intro_source.splitlines()[0][:_INTRO_MAX] if intro_source else ""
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


def _match_section(line: str) -> re.Match[str] | None:
    return SECTION_WORD_RE.match(line) or SECTION_RE.match(line)


def _starts_numbered(block: str) -> bool:
    return bool(CLAUSE_RE.match(block) or _match_section(block.split("\n", 1)[0]))


def _is_sentence(title: str) -> bool:
    return len(title) > _HEADING_MAX or title.endswith((".", ":", ";", ","))


def _drop_title_line(text: str) -> str:
    """Drop the document's own title line ("Shopee Voucher Terms") if it leads the text."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if _starts_numbered(stripped):
            return text
        return "\n".join(lines[:i] + lines[i + 1 :])
    return text


@dataclass
class _Clause:
    number: str
    section_title: str
    body: list[str]
    group: int  # ordinal of the unnumbered group heading it sits under (0 = none)
    group_label: str | None  # "B" for a "(B) ..." heading
    heading_only: bool = False  # numbered section title with no text of its own


def _parse_clauses(blocks: list[str]) -> tuple[list[str], list[_Clause]]:
    intro: list[str] = []
    clauses: list[_Clause] = []
    current_title = ""
    group, group_label = 0, None
    for i, block in enumerate(blocks):
        if LAST_UPDATED_RE.match(block):
            continue  # document metadata, not policy content
        first_line, _, rest = block.partition("\n")
        clause_match = CLAUSE_RE.match(block)
        section_match = None if clause_match else _match_section(first_line)
        heading_match = (
            None
            if clause_match or section_match
            else GROUP_HEADING_RE.match(block)
            if i + 1 < len(blocks) and _starts_numbered(blocks[i + 1])
            else None
        )
        if clause_match:
            body = (clause_match.group(2) or "").strip()
            clauses.append(
                _Clause(clause_match.group(1), current_title, [body] if body else [], group, group_label)
            )
        elif section_match:
            number, title = section_match.group(1), section_match.group(2).strip()
            if _is_sentence(title):  # flat numbered clause: the "title" is its text
                clauses.append(
                    _Clause(
                        number, current_title, ["\n".join(filter(None, [title, rest]))], group, group_label
                    )
                )
            else:
                current_title = title
                clauses.append(
                    _Clause(number, title, [rest] if rest else [], group, group_label, heading_only=not rest)
                )
        elif heading_match:
            group += 1
            group_label = heading_match.group(1)
            current_title = heading_match.group(2).strip()
        elif clauses:
            clauses[-1].body.append(block)
            clauses[-1].heading_only = False
        else:
            intro.append(block)
    return intro, clauses


def _label_clauses(clauses: list[_Clause]) -> list[str]:
    """Clause labels, unique within the document.

    Numbers are used as-is unless numbering restarts under group headings, in
    which case every grouped clause is qualified by its group ("B.1", "G2.1").
    """
    labels = [c.number for c in clauses]
    if len(set(labels)) != len(labels):
        labels = [f"{c.group_label or f'G{c.group}'}.{c.number}" if c.group else c.number for c in clauses]
    seen: dict[str, int] = {}
    unique = []
    for label in labels:  # last resort for documents that repeat numbers with no headings
        seen[label] = seen.get(label, 0) + 1
        unique.append(label if seen[label] == 1 else f"{label}-{seen[label]}")
    return unique


def parse_policy(text: str, *, doc_id: str, doc_title: str) -> list[PolicyChunk]:
    """Parse a section-numbered policy document into retrievable chunks."""
    blocks = _paragraph_blocks(_drop_title_line(_normalize(text)))
    intro, clauses = _parse_clauses(blocks)

    chunks: list[PolicyChunk] = []
    if intro:
        chunks.extend(_clause_chunks(doc_id, doc_title, INTRO_CLAUSE, "", intro))
    for clause, label in zip(clauses, _label_clauses(clauses), strict=True):
        body = [b for b in clause.body if b]
        if not body:
            has_subclauses = any(
                o.group == clause.group and o.number.startswith(clause.number + ".") for o in clauses
            )
            if has_subclauses or not clause.heading_only:
                continue  # header-only section (its sub-clauses carry the content)
            body = [clause.section_title]  # short flat item ("3. Used cosmetics")
        chunks.extend(_clause_chunks(doc_id, doc_title, label, clause.section_title, body))
    return chunks
