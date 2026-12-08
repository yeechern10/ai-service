# Source Register

This directory stores external source documents used by the AI customer service prototype and records their origin, scope, and limitations.

## SRC-001 — Shopee Malaysia Refunds and Return Policy

- **Local copy:** [SRC-001-shopee-my-returns-refunds-policy.txt](<project-root>/data/policies/shopee-my-returns-refunds-policy-05112026.txt)
- **Official source:** [Shopee Malaysia Help Centre — Refunds and Return Policy](https://help.shopee.com.my/portal/4/article/77221-Refunds-and-Return-Policy)
- **Jurisdiction/platform:** Shopee Malaysia
- **Last updated date stated in supplied text:** 5 November 2026
- **Captured:** 8 December 2026, from the text supplied for this project
- **Intended use:** English-language RAG demonstration for policy lookup, citation, and refund-workflow prototyping.
- **Attribution:** Shopee Malaysia Help Centre. The local text is the user-supplied policy document; consult the official page for the authoritative current version.
- **Important limitation:** This is Shopee's platform policy. It is not an Olist seller policy, a policy authored by this project, or automatically applicable to Olist sample transactions. The prototype must identify it as a Shopee Malaysia reference/demo policy and must not present it as the governing terms for an Olist order.
- **Implementation note:** The agent may retrieve and explain relevant clauses with citations to section numbers. Eligibility decisions in the demo must be labeled as simulations based on this reference; edge cases, exclusions, category restrictions, quotas, disputes, or missing facts should be escalated/marked uncertain rather than treated as an authoritative refund decision.
- **Review note:** Re-check the official source before any update or real-world use because platform policies can change.

