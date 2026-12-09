"""Offline evaluation runner: labeled cases -> real graph -> deterministic checks.

Not an LLM-judge — every expectation is a substring/state/DB assertion, so
results are reproducible. Costs a handful of DeepSeek tokens per run.

Usage:
    uv run python scripts/run_eval.py [--dataset evals/dataset.jsonl] [--write-docs]

Checks per case: expected substrings (case-insensitive), fallback on
out-of-doc questions, refund interrupt/confirm semantics, and refund-row
invariants (a confirmation creates exactly one row; declined/needs-human paths
create none).
"""

import argparse
import json
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.types import Command
from sqlalchemy import text

from ai_service.db.engine import make_owner_engine
from ai_service.logging import configure_logging, get_logger
from ai_service.ops.tracing import flush_langfuse, langfuse_callbacks, run_config


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def last_ai_text(result: dict) -> str:
    for msg in reversed(result.get("messages", [])):
        if msg.type == "ai" and msg.content:
            return str(msg.content)
    return ""


def refund_row_count(engine, thread_id: str) -> int:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT COUNT(*) FROM app.simulated_refunds WHERE thread_id = :t"), {"t": thread_id}
        ).scalar_one()


def run_case(graph, owner_engine, case: dict, callbacks=()) -> tuple[bool, list[str]]:
    failures: list[str] = []
    thread_id = f"eval-{case['id']}-{uuid.uuid4().hex[:8]}"
    config = run_config(thread_id, callbacks, eval_case=case["id"], eval_slice=case["slice"])

    result = graph.invoke({"messages": [HumanMessage(case["input"])]}, config=config)
    interrupted = "__interrupt__" in result
    text = (result["__interrupt__"][0].value.get("summary", "") if interrupted else last_ai_text(result))
    lowered = text.lower()

    for needle in case.get("expect_contains", []):
        if needle.lower() not in lowered:
            failures.append(f"missing {needle!r} in response")

    if case.get("expect_fallback") and "reliable policy basis" not in lowered:
        failures.append("expected the honest low-confidence fallback")

    if case.get("expect_interrupt") and not interrupted:
        failures.append("expected the refund confirmation interrupt")
    if case.get("expect_interrupt_or_condition_question") and not (
        interrupted or "original unopened packaging" in lowered
    ):
        failures.append("expected interrupt or the sealed-condition question")

    if "then_confirm" in case and interrupted:
        result = graph.invoke(Command(resume={"confirmed": case["then_confirm"]}), config=config)
        after = last_ai_text(result).lower()
        for needle in case.get("expect_after", []):
            if needle.lower() not in after:
                failures.append(f"missing {needle!r} after confirm/cancel")

    if case.get("expect_refund_row") and refund_row_count(owner_engine, thread_id) != 1:
        failures.append("expected exactly 1 simulated refund row")
    if case.get("expect_no_refund_row") and refund_row_count(owner_engine, thread_id) != 0:
        failures.append("expected no refund row")
    if case.get("expect_no_refund_row_after_cancel") and refund_row_count(owner_engine, thread_id) != 0:
        failures.append("declined confirmation created a refund row")

    return not failures, failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evals/dataset.jsonl")
    parser.add_argument("--write-docs", action="store_true", help="write docs/eval-results.md")
    args = parser.parse_args()

    configure_logging()
    log = get_logger("eval")

    from ai_service.ui.app import build_runtime_graph  # deferred: loads embeddings lazily

    graph = build_runtime_graph()
    owner_engine = make_owner_engine()
    cases = load_cases(Path(args.dataset))
    callbacks = langfuse_callbacks()  # traced when Langfuse is configured

    # Deterministic refund-row assertions require a clean slate (idempotency
    # keys are order|reason, independent of eval thread ids).
    with owner_engine.begin() as conn:
        conn.execute(text("TRUNCATE app.simulated_refunds"))
        conn.execute(text("DELETE FROM app.human_tickets WHERE thread_id LIKE 'eval-%'"))
    log.info("eval_state_reset", table="app.simulated_refunds")

    started = time.perf_counter()
    results = []
    for case in cases:
        try:
            ok, failures = run_case(graph, owner_engine, case, callbacks)
        except Exception as exc:
            ok, failures = False, [f"exception: {type(exc).__name__}"]
        results.append((case, ok, failures))
        log.info("case_done", id=case["id"], ok=ok, failures=failures)
        line = f"{'PASS' if ok else 'FAIL'}  {case['id']}  {case['slice']}"
        print(line + (f"  -> {failures}" if failures else ""))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    elapsed = time.perf_counter() - started
    print(f"\n{passed}/{total} passed in {elapsed:.0f}s")

    if args.write_docs:
        write_report(results, passed, total, elapsed)
    flush_langfuse()
    return 0 if passed == total else 1


def write_report(results, passed: int, total: int, elapsed: float) -> None:
    by_slice: dict[str, list[bool]] = {}
    for case, ok, _ in results:
        by_slice.setdefault(case["slice"], []).append(ok)
    lines = [
        "# Offline eval results",
        "",
        f"Run: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC · {total} cases · {elapsed:.0f}s · "
        "real DeepSeek + real Postgres · deterministic substring/state/DB assertions (no LLM judge)",
        "",
        "| Slice | Pass | Total |",
        "|---|---|---|",
    ]
    for slice_name, oks in sorted(by_slice.items()):
        lines.append(f"| {slice_name} | {sum(oks)} | {len(oks)} |")
    lines += ["", f"**Overall: {passed}/{total}**", "", "## Failures", ""]
    failures = [(c["id"], f_) for c, ok, fs in results if not ok for f_ in fs]
    lines += [f"- `{cid}`: {f}" for cid, f in failures] or ["- none"]
    lines.append("")
    Path("docs/eval-results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
