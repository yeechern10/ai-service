"""Deterministic refund-eligibility rules engine.

The LLM never decides eligibility — it only classifies the user's free-text
reason into a reason_code. This module maps (order facts, reason_code) to a
decision grounded in SRC-001 clauses, and every output is labeled a SIMULATION
because SRC-001 is Shopee Malaysia's reference policy, not Olist seller policy.

Demo-rule notes (documented limitations, PRD section 11.2):
- The Shopee Guarantee Period is defined in the Shopee ToS, not in SRC-001, so
  the return window is a demo assumption (DEMO_REFUND_WINDOW_DAYS, default 15).
- Olist data is historical (2016-2018), so "now" is anchored to the dataset's
  latest delivery timestamp (services.orders.dataset_now) instead of the wall
  clock. Both facts are stated to the user in the decision reasons.
"""

from datetime import datetime

# Maps each reason code to the SRC-001 clause 2.1 item(s) it rests on.
REASON_TO_CLAUSES: dict[str, list[str]] = {
    "not_received": ["2.1(a)"],
    "defective_or_damaged": ["2.1(b)", "2.1(g)", "2.1(h)"],
    "incomplete": ["2.1(c)"],
    "wrong_item": ["2.1(d)"],
    "not_as_described": ["2.1(e)"],
    "counterfeit": ["2.1(f)"],
    "sealed_unused": ["2.1(j)"],
    "expired": ["2.1(k)"],
    "empty_parcel": ["2.1(l)"],
    "seller_agreement": ["2.1(i)"],
}

REASON_LABELS = {
    "not_received": "item not received",
    "defective_or_damaged": "item defective or damaged",
    "incomplete": "item incomplete (missing quantity or accessories)",
    "wrong_item": "wrong item delivered (size/colour/specification)",
    "not_as_described": "item materially different from its description",
    "counterfeit": "item suspected counterfeit",
    "sealed_unused": "item returned unused in original/sealed condition",
    "expired": "product expired",
    "empty_parcel": "empty or suspicious parcel",
    "seller_agreement": "private agreement with seller",
}

IN_TRANSIT_STATUSES = {"created", "approved", "processing", "invoiced", "shipped"}


def _decision(
    decision: str, reason_code: str, reasons: list[str], extra_refs: list[str] | None = None
) -> dict:
    return {
        "decision": decision,  # eligible | ineligible | needs_human | needs_info
        "reason_code": reason_code,
        "reason_label": REASON_LABELS.get(reason_code, reason_code),
        "reasons": reasons,
        "policy_refs": REASON_TO_CLAUSES.get(reason_code, []) + (extra_refs or []),
        "simulation": True,
    }


def check_eligibility(
    *,
    order_facts: dict,
    reason_code: str,
    window_days: int,
    reference_now: datetime,
    condition_confirmed: bool | None = None,
) -> dict:
    """Evaluate a refund request. Never guesses: unclear boundaries -> needs_human."""
    status = order_facts.get("order_status")
    label = REASON_LABELS.get(reason_code, reason_code)

    if status in ("canceled", "unavailable"):
        return _decision(
            "needs_human",
            reason_code,
            [
                f"The order status is '{status}', which this demo cannot evaluate safely. "
                "The reference policy also stresses that applications are reviewed case by case "
                "and decided at Shopee's sole discretion [SRC-001 §2.4, §2.6]."
            ],
            extra_refs=["2.4", "2.6"],
        )

    if reason_code == "counterfeit":
        return _decision(
            "needs_human",
            reason_code,
            [
                "Counterfeit claims [SRC-001 §2.1(f)] apply only to Shopee Mall and Preferred "
                "Sellers, which cannot be verified for an Olist sample order."
            ],
        )

    if reason_code == "seller_agreement":
        return _decision(
            "needs_human",
            reason_code,
            [
                "A refund by private agreement [SRC-001 §2.1(i)] requires the seller's "
                "confirmation to the platform, which a demo cannot obtain."
            ],
        )

    if reason_code == "not_received":
        if status == "delivered":
            return _decision(
                "needs_human",
                reason_code,
                [
                    "The request says the item was not received [SRC-001 §2.1(a)], but the "
                    "historical order record shows a delivery on "
                    f"{order_facts.get('delivered_at')}. That conflict needs human review."
                ],
            )
        if status in IN_TRANSIT_STATUSES:
            return _decision(
                "eligible",
                reason_code,
                [
                    f"Reason '{label}' matches clause 2.1(a), and the order is still "
                    f"'{status}' (no delivery recorded), so the not-received path applies. "
                    "Note: in-transit refunds are a Malaysia-specific option in this reference "
                    "policy — applied here as a labeled demo assumption."
                ],
            )
        return _decision(
            "needs_human",
            reason_code,
            [f"Order status '{status}' is not a state this demo can evaluate for non-receipt."],
        )

    # All remaining reasons gate on a recorded delivery plus the demo window.
    if status != "delivered":
        return _decision(
            "needs_human",
            reason_code,
            [
                f"The reason '{label}' applies to delivered items, but this order is "
                f"'{status}'. That boundary case goes to human review."
            ],
        )

    delivered_at = datetime.fromisoformat(order_facts["delivered_at"])
    days = (reference_now - delivered_at).total_seconds() / 86400  # float: crisp boundary
    if days > window_days:
        return _decision(
            "needs_human",
            reason_code,
            [
                f"The order was delivered {int(days)} days before the dataset's latest record "
                f"({reference_now:%Y-%m-%d}), outside the {window_days}-day demo return window. "
                "SRC-001 conditions refunds on the Shopee Guarantee Period [SRC-001 §1.1], which "
                "is defined in the Shopee Terms of Service — not in this document — so the window "
                "here is a labeled demo assumption, and borderline cases go to human review."
            ],
            extra_refs=["1.1"],
        )

    if reason_code == "sealed_unused":
        if condition_confirmed is None:
            return _decision(
                "needs_info",
                reason_code,
                ["Sealed/unused returns [SRC-001 §2.1(j)] require the item to be unused, in "
                 "original unopened packaging with tags attached [SRC-001 §6.1]."],
                extra_refs=["6.1"],
            )
        if not condition_confirmed:
            return _decision(
                "ineligible",
                reason_code,
                [
                    "For an original/sealed-condition return, the item must be unused with "
                    "packaging, seals and tags intact [SRC-001 §6.1]. You indicated it is not, "
                    "so this reason does not qualify."
                ],
                extra_refs=["6.1"],
            )
        return _decision(
            "eligible",
            reason_code,
            [
                f"Reason '{label}' matches clause 2.1(j) and you confirmed the item is unused "
                "and sealed [SRC-001 §6.1]. Caveat: certain categories are excluded from "
                "sealed-condition returns [SRC-001 §2.1 footnote]; a real platform would check "
                "the category list — flagged here as a demo limitation."
            ],
            extra_refs=["6.1"],
        )

    return _decision(
        "eligible",
        reason_code,
        [
            f"Reason '{label}' matches clause "
            f"{'/'.join(REASON_TO_CLAUSES[reason_code])}, the order was delivered "
            f"{int(days)} day(s) before the dataset's latest record ({reference_now:%Y-%m-%d}), "
            f"inside the {window_days}-day demo return window. Return conditions in clause 6 "
            "apply; seller-error cases shift shipping fees to the seller [SRC-001 §7(a)]."
        ],
        extra_refs=["6.2", "7(a)"] if reason_code == "defective_or_damaged" else ["6.2"],
    )
