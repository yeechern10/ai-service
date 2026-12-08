"""Eligibility rules matrix — pure function tests, no LLM/DB."""

from datetime import datetime

import pytest

from ai_service.services.eligibility import check_eligibility

NOW = datetime(2018, 9, 3)  # dataset's latest record acts as the demo clock


def facts(order_status="delivered", delivered_at="2018-09-01 10:00", total=133.46):
    return {
        "order_status": order_status,
        "delivered_at": delivered_at,
        "total_paid": total,
        "item_count": 1,
    }


@pytest.mark.parametrize(
    ("reason_code", "kw", "expected"),
    [
        # not-received paths (clause 2.1(a))
        ("not_received", {"order_status": "shipped"}, "eligible"),  # in-transit refund path
        ("not_received", {"order_status": "processing"}, "eligible"),
        ("not_received", {"order_status": "delivered"}, "needs_human"),  # data conflict
        # delivery-gated reasons
        ("defective_or_damaged", {}, "eligible"),
        ("incomplete", {}, "eligible"),
        ("wrong_item", {}, "eligible"),
        ("not_as_described", {}, "eligible"),
        ("expired", {}, "eligible"),
        ("empty_parcel", {}, "eligible"),
        ("defective_or_damaged", {"order_status": "shipped"}, "needs_human"),  # damage before delivery
        # window boundary (demo window = 15 days before dataset end)
        ("defective_or_damaged", {"delivered_at": "2018-08-19 10:00"}, "eligible"),  # ~14.6 days
        ("defective_or_damaged", {"delivered_at": "2018-08-17 10:00"}, "needs_human"),  # ~16.6 days
        # canceled/unavailable
        ("defective_or_damaged", {"order_status": "canceled"}, "needs_human"),
        # verification-dependent reasons
        ("counterfeit", {}, "needs_human"),  # Mall/Preferred sellers only (2.1(f) footnote)
        ("seller_agreement", {}, "needs_human"),  # requires seller confirmation (2.1(i))
    ],
)
def test_eligibility_matrix(reason_code, kw, expected):
    result = check_eligibility(
        order_facts=facts(**kw), reason_code=reason_code, window_days=15, reference_now=NOW
    )
    assert result["decision"] == expected
    assert result["simulation"] is True
    assert result["policy_refs"]


def test_sealed_condition_gate():
    base = dict(order_facts=facts(), reason_code="sealed_unused", window_days=15, reference_now=NOW)
    assert check_eligibility(**base)["decision"] == "needs_info"  # must ask first
    assert check_eligibility(**base, condition_confirmed=True)["decision"] == "eligible"
    assert check_eligibility(**base, condition_confirmed=False)["decision"] == "ineligible"


def test_reasons_cite_clauses_and_state_demo_assumptions():
    result = check_eligibility(
        order_facts=facts(), reason_code="defective_or_damaged", window_days=15, reference_now=NOW
    )
    assert "2.1(b)" in result["policy_refs"]
    assert result["simulation"] is True
    assert "demo return window" in " ".join(result["reasons"])

    expired = check_eligibility(
        order_facts=facts(delivered_at="2016-10-31 21:25"),
        reason_code="defective_or_damaged",
        window_days=15,
        reference_now=NOW,
    )
    assert expired["decision"] == "needs_human"
    assert "Guarantee Period" in " ".join(expired["reasons"])  # names the SRC-001 gap honestly
