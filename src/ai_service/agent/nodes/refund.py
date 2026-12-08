"""Refund workflow nodes — the deterministic core of the agent.

    refund_collect ──ask────> refund_respond (pending_action set, END)
                  └─lookup──> refund_order_lookup ─ok─> refund_policy_retrieve ─ok─> refund_eligibility
                              └not_found/error─> refund_respond          └no basis─> refund_respond
    refund_eligibility ─eligible─> refund_confirm (interrupt) ─confirmed─> refund_execute ─> refund_respond
                      └ineligible / needs_human / needs_info─────────────────────────> refund_respond

The LLM is used only to classify the user's free-text reason into a reason
code. Eligibility is decided by services/eligibility.py; execution is a plain
service call behind an interrupt-confirmed edge; every user-facing text is
templated in prompts.py.
"""

import hashlib
import re
from datetime import UTC, datetime

from langchain_core.messages import AIMessage
from langgraph.types import interrupt
from pydantic import BaseModel

from ai_service.agent.prompts import (
    REFUND_ASK_CONDITION,
    REFUND_ASK_ORDER,
    REFUND_ASK_REASON,
    REFUND_CANCELLED,
    REFUND_EXECUTE_ERROR,
    REFUND_LOOKUP_ERROR,
    REFUND_NO_POLICY_BASIS,
    REFUND_ORDER_NOT_FOUND,
    REFUND_POLICY_NOTE,
    REFUND_REASON_UNCLEAR,
    render_confirmation_summary,
)
from ai_service.agent.state import AgentState, last_user_text
from ai_service.config import Settings, get_settings
from ai_service.ops.events import record_event
from ai_service.services import orders as order_service
from ai_service.services import refunds as refund_service
from ai_service.services.eligibility import REASON_TO_CLAUSES, check_eligibility

CANCEL_RE = re.compile(r"\b(cancel|never mind|forget it|stop)\b", re.I)
YES_RE = re.compile(r"\b(yes|yeah|yep|correct|confirm|sealed|unopened|unused|intact)\b", re.I)
NO_RE = re.compile(r"\b(no|nope|used|opened|worn|washed|damaged)\b", re.I)

REASON_CODES = [*list(REASON_TO_CLAUSES), "unclear"]


class ReasonClassification(BaseModel):
    """Map the customer's free-text refund reason to a clause 2.1 ground."""

    reason_code: str  # validated against REASON_TO_CLAUSES after the call


REASON_SYSTEM = (
    "Map the customer's refund reason to exactly one code (return JSON): "
    + ", ".join(REASON_CODES)
    + ". Use 'unclear' if none fits."
)


def make_reason_classifier(llm):
    structured = llm.with_structured_output(ReasonClassification)

    def classify(message: str) -> str:
        code = structured.invoke([("system", REASON_SYSTEM), ("human", message)]).reason_code
        return code if code in REASON_TO_CLAUSES else "unclear"

    return classify


def parse_yes_no(message: str) -> bool | None:
    yes, no = bool(YES_RE.search(message)), bool(NO_RE.search(message))
    if yes and not no:
        return True
    if no and not yes:
        return False
    return None


def _stage(refund: dict, stage: str, **extra) -> dict:
    return {"refund": {**refund, "stage": stage}, **extra}


# --- collect -----------------------------------------------------------------


def make_refund_collect_node(reason_classifier=None, llm=None):
    classifier = reason_classifier

    def refund_collect(state: AgentState) -> dict:
        nonlocal classifier
        refund = dict(state.get("refund") or {})
        message = last_user_text(state)

        if CANCEL_RE.search(message):
            return _stage({}, "cancelled", pending_action=None)

        if state.get("pending_action") == "refund_condition":
            answer = parse_yes_no(message)
            if answer is None:
                if refund.get("asked_condition_twice"):
                    return _stage(refund, "reason_unclear", pending_action=None)
                refund["asked_condition_twice"] = True
                return _stage(refund, "ask_condition")  # keep pending_action
            refund["condition_confirmed"] = answer
            return _stage(refund, "eligibility", pending_action=None)

        if not state.get("order_reference"):
            if refund.get("asked") == "order":
                return _stage(refund, "needs_human_no_order", pending_action=None)
            refund["asked"] = "order"
            return _stage(refund, "ask_order", pending_action="refund_collect")

        if not refund.get("reason_code"):
            if classifier is None:  # lazy: building it needs a real LLM with structured output
                classifier = make_reason_classifier(llm)
            try:
                code = classifier(message)
            except Exception:
                code = "unclear"
            if code == "unclear":
                if refund.get("asked") == "reason":
                    return _stage(refund, "reason_unclear", pending_action=None)
                refund["asked"] = "reason"
                return _stage(refund, "ask_reason", pending_action="refund_collect")
            refund["reason_code"] = code
            refund["reason_text"] = message[:500]

        return _stage(refund, "lookup", pending_action=None)

    return refund_collect


def route_after_collect(state: AgentState) -> str:
    stage = (state.get("refund") or {}).get("stage", "")
    if stage == "lookup":
        return "refund_order_lookup"
    if stage == "eligibility":
        return "refund_eligibility"
    return "refund_respond"


# --- order lookup + policy retrieval ------------------------------------------


def make_refund_order_lookup_node(order_lookup=None):
    lookup = order_lookup or order_service.get_order_status

    def refund_order_lookup(state: AgentState) -> dict:
        try:
            facts = lookup(state["order_reference"])
        except Exception:
            return {"refund": {**(state.get("refund") or {}), "stage": "lookup_error"}}
        if not facts.get("found"):
            return {"refund": {**(state.get("refund") or {}), "stage": "order_not_found"}}
        return {
            "order_facts": facts,
            "order_id": facts["order_id"],
            "refund": {**(state.get("refund") or {}), "stage": "policy"},
        }

    return refund_order_lookup


def route_after_refund_lookup(state: AgentState) -> str:
    stage = (state.get("refund") or {}).get("stage")
    return "refund_policy_retrieve" if stage == "policy" else "refund_respond"


def make_refund_policy_retrieve_node(retriever):
    def refund_policy_retrieve(state: AgentState) -> dict:
        refund = state.get("refund", {})
        query = f"refund return eligibility {refund.get('reason_code', '')} {refund.get('reason_text', '')}"
        result = retriever(query)
        if result.below_threshold:
            return _stage(refund, "no_policy_basis")
        return _stage(
            refund,
            "eligibility",
            retrieved=[c.__dict__ for c in result.chunks],
            sources_panel=[
                {
                    "citation": c.citation,
                    "doc_title": c.doc_title,
                    "jurisdiction": c.jurisdiction,
                    "clause_no": c.clause_no,
                    "section_title": c.section_title,
                    "score": round(c.score, 3),
                }
                for c in result.chunks
            ],
        )

    return refund_policy_retrieve


def route_after_refund_policy(state: AgentState) -> str:
    stage = (state.get("refund") or {}).get("stage")
    return "refund_eligibility" if stage == "eligibility" else "refund_respond"


# --- eligibility ---------------------------------------------------------------


def make_refund_eligibility_node(settings: Settings | None = None, dataset_now_fn=None):
    s = settings or get_settings()
    now_fn = dataset_now_fn or order_service.dataset_now

    def refund_eligibility(state: AgentState) -> dict:
        refund = dict(state.get("refund") or {})
        facts = state.get("order_facts") or {}
        try:
            reference_now = now_fn()
        except Exception:
            return _stage(refund, "lookup_error")
        result = check_eligibility(
            order_facts=facts,
            reason_code=refund["reason_code"],
            window_days=s.demo_refund_window_days,
            reference_now=reference_now,
            condition_confirmed=refund.get("condition_confirmed"),
        )
        refund["eligibility"] = result
        if result["decision"] == "eligible":
            # generated pre-interrupt so it survives the confirm node's restart
            key = hashlib.sha256(f"{state['order_id']}|{refund['reason_code']}".encode()).hexdigest()
            refund["idempotency_key"] = key
            refund["amount"] = facts.get("total_paid")
            return _stage(refund, "confirm")
        if result["decision"] == "needs_info":
            return _stage(refund, "ask_condition", pending_action="refund_condition")
        if result["decision"] == "ineligible":
            return _stage(refund, "ineligible")
        return _stage(refund, "needs_human")

    return refund_eligibility


def route_after_eligibility(state: AgentState) -> str:
    stage = (state.get("refund") or {}).get("stage")
    return "refund_confirm" if stage == "confirm" else "refund_respond"


# --- confirm (interrupt) + execute ---------------------------------------------


def refund_confirm(state: AgentState) -> dict:
    # Everything before interrupt() must stay side-effect-free: on resume the
    # node re-runs from the top and interrupt() returns the resume value.
    refund = state.get("refund") or {}
    summary = render_confirmation_summary(
        order_reference=state["order_reference"],
        order_facts=state["order_facts"],
        refund=refund,
        eligibility=refund["eligibility"],
    )
    decision = interrupt({"type": "refund_confirmation", "summary": summary})
    confirmed = isinstance(decision, dict) and decision.get("confirmed") is True
    stage = "confirmed" if confirmed else "cancelled"
    update = {"confirmed": confirmed, "stage": stage}
    if confirmed:
        update["confirmed_at"] = datetime.now(UTC).isoformat()
    return {"refund": {**refund, **update}, "pending_action": None}


def route_after_confirm(state: AgentState) -> str:
    return "refund_execute" if (state.get("refund") or {}).get("confirmed") else "refund_respond"


def make_refund_execute_node(executor=None):
    run = executor or refund_service.execute_simulated_refund

    def refund_execute(state: AgentState, config) -> dict:
        refund = state.get("refund") or {}
        if not refund.get("confirmed"):  # belt-and-braces: never execute unconfirmed
            return _stage(refund, "cancelled")
        eligibility = refund["eligibility"]
        facts = state.get("order_facts") or {}
        payment_type = facts["payments"][0]["type"] if facts.get("payments") else None
        try:
            result = run(
                idempotency_key=refund["idempotency_key"],
                thread_id=(config or {}).get("configurable", {}).get("thread_id"),
                order_id=state["order_id"],
                amount=refund["amount"],
                payment_type=payment_type,
                eligibility_snapshot=eligibility,
                policy_refs=eligibility["policy_refs"],
                confirmed_at=datetime.fromisoformat(refund["confirmed_at"]),
            )
        except Exception:
            return _stage(refund, "execute_error")
        refund["result"] = result
        stage = "executed" if result["status"] == "executed" else "already_processed"
        record_event(
            "simulated_refund",
            thread_id=(config or {}).get("configurable", {}).get("thread_id"),
            node="refund_execute",
            meta={"status": result["status"], "order_id": state.get("order_id")},
        )
        return _stage(refund, stage)

    return refund_execute


# --- user-facing responses (all templated) --------------------------------------


def _refund_outcome_text(refund: dict) -> str:
    stage = refund.get("stage", "")
    eligibility = refund.get("eligibility") or {}
    reasons = eligibility.get("reasons", [])
    refs = eligibility.get("policy_refs", [])

    header = ""
    if stage == "ineligible":
        header = "I've reviewed the request: **not eligible** under the demo rules.\n\n"
    elif stage == "needs_human":
        header = (
            "I've reviewed the request and **can't decide it automatically** — it needs human "
            "review. I can open a demo human follow-up record (local only, never sent to a real "
            "support desk).\n\n"
        )
    elif stage == "executed":
        header = (
            f"✅ Simulated refund recorded (id `{refund.get('result', {}).get('refund_id', '')}`).\n\n"
        )
    elif stage == "already_processed":
        header = (
            "This refund was already recorded earlier — a duplicate confirmation or retry does "
            "not create a second simulated refund (idempotent execution).\n\n"
        )

    if not header:
        return ""

    body = ""
    if reasons:
        body += "\n".join(f"- {r}" for r in reasons) + "\n"
    if refs:
        body += "\nPolicy basis: " + ", ".join(f"[SRC-001 §{c}]" for c in refs) + "\n"
    if refund.get("amount") and stage in ("executed", "already_processed"):
        body += (
            f"\nSimulated amount: R$ {refund['amount']:.2f} via the original "
            "payment method [SRC-001 §8.1]."
        )
    return header + body + "\n" + REFUND_POLICY_NOTE


def make_refund_respond_node():
    def refund_respond(state: AgentState) -> dict:
        refund = state.get("refund") or {}
        stage = refund.get("stage", "")
        text = {
            "ask_order": REFUND_ASK_ORDER,
            "ask_reason": REFUND_ASK_REASON,
            "ask_condition": REFUND_ASK_CONDITION,
            "cancelled": REFUND_CANCELLED,
            "order_not_found": REFUND_ORDER_NOT_FOUND,
            "lookup_error": REFUND_LOOKUP_ERROR,
            "no_policy_basis": REFUND_NO_POLICY_BASIS,
            "reason_unclear": REFUND_REASON_UNCLEAR,
            "needs_human_no_order": REFUND_REASON_UNCLEAR,
            "execute_error": REFUND_EXECUTE_ERROR,
        }.get(stage) or _refund_outcome_text(refund)

        updates: dict = {"messages": [AIMessage(content=text)]}
        if stage not in ("ask_order", "ask_reason", "ask_condition"):
            updates["sources_panel"] = state.get("sources_panel") or []
        return updates

    return refund_respond
