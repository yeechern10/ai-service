# ruff: noqa: E501  (one-line-per-source register table)
"""Register of the policy documents the RAG knowledge base ingests.

Mirrors docs/data/policies.md (the source register: provenance, capture date,
limitations). Every source is Shopee Malaysia platform policy used as a demo
reference — never Olist policy. SRC-001 is the refunds policy the refund
workflow and evals are built on; doc IDs are stable once assigned.
"""

from dataclasses import dataclass
from pathlib import Path

POLICY_DIR = Path("data/policies")
JURISDICTION = "Shopee Malaysia"
_HC = "https://help.shopee.com.my/portal/4/article/"


@dataclass(frozen=True)
class PolicySource:
    doc_id: str
    title: str
    filename: str
    source_url: str
    version: str  # "Last updated" date stated in the captured text (ISO)
    category: str = "platform_policy"

    @property
    def path(self) -> Path:
        return POLICY_DIR / self.filename


# fmt: off
POLICY_SOURCES: tuple[PolicySource, ...] = (
    PolicySource("SRC-001", "Shopee Malaysia Refunds and Return Policy", "shopee-my-returns-refunds-policy-05112026.txt", _HC + "77221-Refunds-and-Return-Policy", "2026-11-05", category="refunds_returns"),
    PolicySource("SRC-002", "Shopee Malaysia Terms of Service", "shopee-my-terms-of-service-09102026.txt", _HC + "77215-Shopee-Terms-of-Service", "2026-10-09"),
    PolicySource("SRC-003", "Shopee Malaysia Privacy Policy", "shopee-my-privacy-policy-13052026.txt", _HC + "77216-Shopee-Privacy-Policy", "2026-05-13"),
    PolicySource("SRC-004", "Shopee Malaysia Anti-Bribery and Anti-Corruption Policy", "shopee-my-anti-bribery-policy-or-anti-corruption-policy-19092025.txt", _HC + "186886-Anti-Bribery-Policy-%2F-Anti-Corruption-Policy", "2025-09-19"),
    PolicySource("SRC-005", "Shopee Malaysia Prohibited and Restricted Items Policy", "shopee-my-prohibited-and-restricted-items-policy-22052025.txt", _HC + "77220", "2025-05-22"),
    PolicySource("SRC-006", "Shopee Malaysia Mall Terms of Service", "shopee-my-mall-terms-of-service-20112025.txt", _HC + "77223", "2025-11-20"),
    PolicySource("SRC-007", "Shopee Malaysia Advertising Policy", "shopee-my-advertising-policy-11052023.txt", _HC + "77222", "2023-05-11"),
    PolicySource("SRC-008", "Shopee Malaysia SCommerce Terms of Sale", "shopee-my-scommerce-terms-of-sale-19122018.txt", _HC + "77224", "2018-12-19"),
    PolicySource("SRC-009", "Shopee Malaysia Seller Affiliate Programme Terms and Conditions", "shopee-my-seller-affiliate-programme-terms-15052023.txt", _HC + "77233", "2023-05-15"),
    PolicySource("SRC-010", "Shopee Malaysia ShopeeFood General Menu and Content Policy", "shopee-my-shopeefood-general-menu-and-content-policy-22052025.txt", _HC + "77234", "2025-05-22"),
    PolicySource("SRC-011", "Shopee Malaysia ShopeeFood Terms of Service", "shopee-my-shopeefood-terms-of-service-10062025.txt", _HC + "77236", "2025-06-10"),
    PolicySource("SRC-012", "Shopee Malaysia Video Terms of Service", "shopee-my-video-terms-of-service-17042024.txt", _HC + "145054", "2024-04-17"),
    PolicySource("SRC-013", "Shopee Malaysia Influencer Terms of Service - General Terms", "shopee-my-influencer-terms-of-service-general-terms-07092022.txt", _HC + "105009", "2022-09-07"),
    PolicySource("SRC-014", "Shopee Malaysia Shopee x Remobie Trade-In Program Terms & Conditions", "shopee-my-remobie-trade-in-program-terms-08072025.txt", _HC + "180796", "2025-07-08"),
    PolicySource("SRC-015", "Shopee Malaysia Live Terms of Service", "shopee-my-live-terms-of-service-31072025.txt", _HC + "183505", "2025-07-31"),
    PolicySource("SRC-016", "Shopee Malaysia Terms and Conditions for Brand Membership Program (Sellers)", "shopee-my-brand-membership-program-sellers-terms-28082025.txt", _HC + "185330", "2025-08-28"),
    PolicySource("SRC-017", "Shopee Malaysia Direct Programme Terms and Conditions", "shopee-my-direct-programme-terms-14112025.txt", _HC + "163668", "2025-11-14"),
    PolicySource("SRC-018", "Shopee Malaysia Delivery Partners Terms of Service", "shopee-my-delivery-partners-terms-of-service-24082023.txt", _HC + "77235", "2023-08-24"),
    PolicySource("SRC-019", "Shopee Malaysia Real Time Bidding in the Shopee Bid Programme", "shopee-my-real-time-bidding-bid-programme-02122025.txt", _HC + "150363", "2025-12-02"),
    PolicySource("SRC-020", "Shopee Malaysia Instant Mart Seller Terms and Conditions", "shopee-my-instant-mart-seller-terms-05122025.txt", _HC + "191734", "2025-12-05"),
    PolicySource("SRC-021", "Shopee Malaysia Voucher Terms", "shopee-my-voucher-terms-08122025.txt", _HC + "163108", "2025-12-08"),
    PolicySource("SRC-022", "Shopee Malaysia Affiliate Marketing Solutions Program (Participating Seller) Terms and Conditions", "shopee-my-affiliate-marketing-solutions-program-participating-seller-terms-13012026.txt", _HC + "121770", "2026-01-13"),
    PolicySource("SRC-023", "Shopee Malaysia International Platform Terms of Service", "shopee-my-international-platform-terms-of-service-06072026.txt", _HC + "77240", "2026-07-06"),
    PolicySource("SRC-024", "Shopee Malaysia Add On Installation Terms and Conditions", "shopee-my-add-on-installation-terms-12082026.txt", _HC + "204765", "2026-08-12"),
    PolicySource("SRC-025", "Shopee Malaysia ShopeeFood Merchant General Terms and Conditions", "shopee-my-shopeefood-merchant-general-terms-12082026.txt", _HC + "77237", "2026-08-12"),
    PolicySource("SRC-026", "Shopee Malaysia Affiliate Program Terms and Conditions", "shopee-my-affiliate-program-terms-27082026.txt", _HC + "77229", "2026-08-27"),
    PolicySource("SRC-027", "Shopee Malaysia Off-Platform Advertising Terms of Services", "shopee-my-off-platform-advertising-terms-of-services-03092026.txt", _HC + "77239", "2026-09-03"),
    PolicySource("SRC-028", "Shopee Malaysia Seller Shipping Fee Saver Programme Terms of Service", "shopee-my-seller-shipping-fee-saver-programme-terms-of-service-01112026.txt", _HC + "143926", "2026-11-01"),
    PolicySource("SRC-029", "Shopee Malaysia AI Terms of Service", "shopee-my-ai-terms-of-service-30112026.txt", _HC + "170689", "2026-11-30"),
    PolicySource("SRC-030", "Shopee Malaysia Chatbot Terms of Service", "shopee-my-chatbot-terms-of-service-30112026.txt", _HC + "158160", "2026-11-30"),
)
# fmt: on


def get_source(doc_id: str) -> PolicySource:
    for source in POLICY_SOURCES:
        if source.doc_id == doc_id:
            return source
    raise KeyError(f"unknown policy doc_id {doc_id!r}; registered: {[s.doc_id for s in POLICY_SOURCES]}")
