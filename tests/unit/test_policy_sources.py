"""The policy source register must match the files on disk and keep SRC-001 stable."""

from pathlib import Path

from ai_service.config import Settings
from ai_service.rag.sources import POLICY_SOURCES, get_source

ROOT = Path(__file__).parents[2]


def test_doc_ids_and_files_unique():
    assert len({s.doc_id for s in POLICY_SOURCES}) == len(POLICY_SOURCES)
    assert len({s.filename for s in POLICY_SOURCES}) == len(POLICY_SOURCES)


def test_every_source_file_exists():
    missing = [s.filename for s in POLICY_SOURCES if not (ROOT / s.path).is_file()]
    assert not missing


def test_every_policy_file_is_registered():
    registered = {s.filename for s in POLICY_SOURCES}
    on_disk = {p.name for p in (ROOT / "data" / "policies").glob("*.txt")}
    assert on_disk == registered


def test_doc_ids_fit_the_column():
    assert all(len(s.doc_id) <= 32 for s in POLICY_SOURCES)  # knowledge_documents.doc_id


def test_src001_is_the_refunds_policy_and_matches_config_default():
    src = get_source("SRC-001")
    assert src.category == "refunds_returns"
    assert str(src.path).replace("\\", "/") == Settings.model_fields["policy_doc_path"].default


def test_registered_in_policies_register():
    register = (ROOT / "docs" / "data" / "policies.md").read_text(encoding="utf-8")
    assert all(f"data/policies/{s.filename}" in register for s in POLICY_SOURCES)
