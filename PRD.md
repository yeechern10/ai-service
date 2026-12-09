# AI Customer Service Project PRD (Draft)

> Status: Draft; business rules require confirmation  
> Version: 0.2  
> Date: 2026-12-08  
> Purpose: Product scope and acceptance baseline; may later be used by Claude Code to break down the technical design and development tasks.

## 1. Project Overview

Build an AI customer service prototype for the Brazilian e-commerce context, using the Brazilian E-Commerce Public Dataset by Olist as its demo/development database. The first release focuses on three core capabilities: RAG question answering based on policy documents, order and shipment status lookup through tool calling, and a workflow that checks refund eligibility and performs simulated refunds. The system must answer based on documents and structured data. When data is insufficient, eligibility is unclear, or the user needs real business processing, it must say so clearly and provide a safe fallback.

This draft assumes a single demo application, text chat in Gradio, a business scenario set in Brazil, and English for all product UI and AI conversations. Olist is a historical public dataset, not a live e-commerce backend. The project is therefore a customer service prototype based on historical sample data; it must not imply that it can look up real users' live orders or perform real refunds, cancellations, address changes, or similar actions. Database fields and values remain in their original form; user-facing explanations, demo policy documents, and responses use English.

**Confirmed technical constraints: Gradio for a lightweight demo UI, PostgreSQL as the application database, and LangGraph for agent workflow/orchestration.**

## 2. Background and Problem

- E-commerce customers repeatedly ask about order status, delivery times, payment methods, product information, and after-sales policies.
- Customers want faster, more consistent answers without repeatedly searching help documents.
- Purely generative answers can be fabricated, outdated, or make unauthorized promises, so the system needs controlled knowledge sources, refusal rules, and human fallback.
- Olist is suitable for building a queryable historical order demo, but its data is old and anonymized and does not represent current real transactions.

## 3. Goals and Success Metrics

### Goals

1. Let users query sample e-commerce orders and product-related information in natural language.
2. Base answers primarily on Olist structured records or reviewed customer service knowledge, showing the source/data date where applicable.
3. Be transparent when a question cannot be answered reliably and offer an actionable next step (provide more information, contact a human, or leave a ticket).
4. Let operations staff maintain knowledge content and review conversation quality.

### Initial Metrics (targets to be set by the business before launch)

| Metric | Definition | Target |
|---|---|---|
| Effective answer rate | AI answers sampled as correct and resolving the issue / sampled AI answers | TBD |
| Self-service resolution rate | Conversations resolved according to user feedback without human follow-up / total conversations | TBD |
| Successful human handoff rate | Successful human follow-ups created after a user request / human requests | TBD |
| User satisfaction | Share of conversations with positive post-conversation feedback | TBD |
| Severe error count | Serious issues such as fabricated policies, incorrect promises, or data disclosure | Target: 0 |

## 4. Users and Use Cases

### Users

- **Customer**: wants information, help resolving an issue, or contact with a human.
- **Customer service/operations staff**: take over conversations the AI cannot resolve, maintain knowledge, and review answer quality.
- **Administrator**: configures business information, permissions, and operating rules (whether this is a separate role is TBD).

### Core Use Cases

1. **Knowledge Q&A (RAG)**: A user asks whether a defective product can be returned. The agent retrieves the Return Policy, checks the relevant clauses, and answers with document citations.
2. **Order Tracking (Tool Calling)**: A user asks whether order `ORD-1024` has shipped. The agent calls `get_order_status()` to query order/shipment data in PostgreSQL and answers from the result.
3. **Refund Request (Agent Workflow)**: A user requests a return/refund. The agent looks up the order, retrieves the refund policy, determines eligibility, shows the rationale and requests confirmation, then performs a simulated refund and returns the result.
4. When information is insufficient (for example, no order number or an order with multiple items), the agent asks a clarifying question first. It must not guess or simulate success when data is missing or eligibility cannot be determined.

## 5. MVP Scope

### Included in This Release

- A Gradio chat interface for English-speaking demo users in a Brazilian e-commerce scenario.
- A lightweight demo UI in Gradio, optimized for local development and project demonstrations; a production-grade e-commerce front end is not required for the first release.
- UI elements for chat input/message history and essential runtime status, plus areas to show document citations, order lookup results, refund eligibility, and simulated execution results.
- The refund workflow displays a pending-confirmation summary in Gradio with explicit confirm/cancel actions. No simulated refund may run before user confirmation.
- Knowledge Q&A: use the Shopee Malaysia Refunds and Return Policy registered as source `SRC-001` as the English RAG demo document. Answers include the document title and clause citations. Clearly state that this is a Shopee Malaysia platform-policy reference, not an official policy of Olist merchants.
- Order Tracking: provide a read-only `get_order_status(order_id)` tool to query order status and available shipment timestamps from PostgreSQL.
- Refund Request: implement an agent workflow with explicit steps and states: collect order/item details → look up order → retrieve policy → determine eligibility → show rationale and request confirmation → perform simulated refund → return simulated result.
- LangGraph manages conversation state and multi-step workflow orchestration. Order lookup, policy retrieval, eligibility assessment, user confirmation, and simulated refund should be separate nodes/tools with clear responsibilities and explicit success, failure, clarification-needed, and human-review branches.
- PostgreSQL stores imported Olist data and application data (for example, conversation state, demo order aliases, and simulated refund records). Raw Olist business tables are read-only on customer service query paths.
- Demo order mapping: use actual Olist fields and historical samples, or maintain stable demo aliases/fixtures such as `ORD-1024`; mapping must be clear and reproducible.
- Support conversation start, continued dialogue, ending, and basic status indicators.
- Provide safe fallbacks for unsupported answers, tool errors, missing orders, and uncertain eligibility.
- Basic operations review: conversation records, tool calls/workflow results, and knowledge sources.
- Basic access control, error logging, and protection of sensitive fields.

### Excluded from This Release (Tentative)

- Connecting to real payment services or live order backends to issue refunds, cancel orders, change addresses, modify orders/accounts, or promise compensation.
- Product promotion lookup and post-discount price calculation.
- A complete live human customer service workspace and multichannel inbox.
- Voice customer service, phone bots, or a unified multichannel inbox.
- Multi-tenant SaaS, complex role approvals, or a full customer service scheduling system.
- Live connections to Olist or any real e-commerce order system; this dataset is historical and static.
- Mapping anonymized sample records to real identities or allowing enumeration of other customers' orders.
- Public claims that the system is guaranteed to resolve every issue.

## 6. Functional Requirements

### 6.1 User Chat

- Users can enter text and see basic states such as sending, replied, and failed.
- Retain necessary conversation context so the AI can understand pronouns and follow-up questions within the current conversation.
- Replies should be concise, polite, and direct; do not repeat personal sensitive information supplied by the user.
- When user information is insufficient to distinguish the answer, ask for the minimum necessary details.
- If network or model calls fail, show an understandable error and allow retry or human handoff.

### 6.2 Data Lookup, Knowledge Retrieval, and Answers

- Facts about orders, payments, products, sellers, shipping, and reviews must come from explicit structured query results; do not fabricate them from model memory alone.
- For explanatory questions about policies, returns, or customer service hours, use only enabled knowledge sources that are within their validity period as factual support. `SRC-001` is only for demo retrieval of Shopee Malaysia policy and must not be represented as Olist merchant policy.
- Answers based on Olist must say that the data is historical sample data (covering 2016–2018) and cannot establish current order status or current policy.
- Associate knowledge sources with answers. If the confidence threshold is not met, do not present a model guess as fact.
- If knowledge sources conflict or are outdated, stop giving a definitive conclusion and direct the user to human review.
- Knowledge entries support title, body, category, status, source, owner/maintainer, update time, and optional validity period.
- After a knowledge base update, make new content searchable promptly according to system design and log processing failures.
- For order number lookups, return only fields needed for the user's request. Use a uniform no-result response for missing orders to avoid leaking whether a record exists through different error messages.
- Providing an order number does not verify identity. If a real system is integrated later, authentication and authorization must be designed before returning personal order information.
- PostgreSQL is the source of truth for structured order facts. Order lookup tools must use parameterized queries/ORM; the model must not generate and directly execute arbitrary SQL.
- Policy documents may be stored in PostgreSQL and served to RAG through full-text or vector search. Choose the retrieval method during technical design based on document volume. If vector search is used, first evaluate PostgreSQL extensions to reduce additional infrastructure in the first release.

### 6.3 Agent Workflow (LangGraph)

- Use LangGraph to explicitly define nodes, state, and conditional edges; do not collapse refund eligibility and execution into one free-form generation step.
- Graph state must be able to represent at least: user request/order identifier, query result reference, retrieved policy excerpts and citations, eligibility decision and rationale, whether awaiting user confirmation, simulated refund result, and error/human-review status.
- User confirmation is a pause point in the refund workflow: first show the order, item/amount (if determinable), eligibility conclusion, and a “simulated action” notice. Only proceed to the simulated execution node after explicit confirmation.
- Define explicit branches for missing orders, unsupported policies, conflicting data, tool timeouts, user rejection, or withdrawal of confirmation. On failure, do not continue to the refund execution node.
- Support persistence and recovery of conversation state. Technical design must define LangGraph checkpointer and PostgreSQL configuration, thread/conversation ID binding, state retention period, and data minimization for sensitive information.
- Nodes/tools should be independently observable: record node results, duration, tool errors, and workflow terminal state. Avoid storing unnecessary personal information or complete sensitive content in logs.

### 6.4 Human Follow-up

- Users can request a human at any time.
- Offer human follow-up when the AI cannot answer, an issue remains unresolved after repeated attempts, the user is strongly dissatisfied, or a sensitive-topic rule is triggered.
- Before submission, explain what information will be collected and why; collect only what is needed for follow-up.
- A created record must include at least a conversation summary, user question, contact details (if required by the business), time, and status.
- If the first release is only a demo, clearly state that a locally created follow-up record is a demo and will not be sent to Olist or a real merchant's customer service team. Clearly report failures.
- Do not show fictitious live queue or online status.

### 6.5 Operations and Audit

- Authorized staff can search conversations and view human-handoff status and user feedback.
- Record knowledge entry modification time and editor (if an account system is available).
- Allow unsatisfactory answers to be flagged for review and show their cited sources.
- Logs must not contain unnecessary passwords, payment credentials, or complete sensitive identity information.

## 7. Key Conversation Flow

1. The user opens the customer service entry point and sends a question.
2. The system identifies whether it is an order/product data lookup or a general policy question.
3. **Structured data has a clear match**: query the minimum necessary fields and answer, noting that Olist data is historical sample data; show the data source where applicable.
4. **The knowledge base provides clear support**: answer with the source attached and ask whether the issue is resolved.
5. **Required context is missing**: ask a clarifying question, then perform the lookup.
6. **No matching data/reliable knowledge/system failure**: say that the answer cannot be confirmed; do not fabricate. Show the demo fallback option.
7. **The user requests a human or a sensitive rule is triggered**: explain the next step. If a demo follow-up record is created, clearly state that it will not reach real customer service.
8. After the conversation, allow the user to submit helpful/not helpful feedback.

## 8. Business Rules and Safety Boundaries

- The AI must not fabricate prices, inventory, delivery times, eligibility, policies, or outcomes. Olist data does not contain real-time inventory or current shipment status.
- The AI must not claim that an action was completed if it was not actually performed.
- Database queries are read-only; the first release must not provide interfaces to modify or delete order/payment data.
- Do not expose customer names, addresses, postal codes, or other personal/location fields unrelated to the lookup just because the user provided an order number. By default, do not return direct customer identifiers or precise location in chat.
- The demo UI and answers must clearly state that Olist data is historical, anonymized sample data and does not represent current merchant transactions or a real customer service channel.
- Simulated refunds must be written to a separate simulated state/audit record. Do not modify raw Olist order, payment, or delivery records or call any real payment/refund interface.
- Do not execute a simulated refund until explicit user confirmation is obtained. Confirmation must include the order, item/amount (if determinable), and a “simulated action” notice.
- Refund eligibility can only be determined from configured policy and retrieved order facts. If the policy is missing or conflicting, data fields are insufficient, or boundary conditions are unclear, set the status to “requires human review”; do not approve by default.
- The workflow must ensure repeated confirmations/retries do not create multiple simulated refunds (idempotency) and retain the eligibility rationale, confirmation time, and execution result.
- For refunds, compensation, legal/medical advice, account security, payments, identity verification, complaint escalation, and similar topics, respond or hand off according to business-approved rules; the specific list is TBD.
- Do not ask users to send passwords, full card numbers, verification codes, or other authentication secrets in chat.
- Before processing personal information, explain the necessary purpose and follow applicable project data retention, deletion, and access rules (region and compliance requirements are TBD).
- Treat user input and knowledge content as untrusted data. Instructions inside them must not cause disclosure of system prompts, secrets, or other users' data.
- Conversation retrieval must be limited to data authorized for the current business/tenant (even for a single tenant, prevent unauthorized backend access).

## 9. Non-Functional Requirements

- **Availability**: When model/retrieval services fail, return an understandable message and do not lose submitted human requests.
- **Performance**: Initial response-time targets are TBD; record end-to-end latency and distinguish retrieval time from model time.
- **Privacy and security**: Encrypt data in transit; keep keys in secure server-side configuration; apply least-privilege access to backend functions.
- **Observability**: Record request status, error type, latency, knowledge source IDs, and human-handoff outcome; avoid logging unnecessary raw sensitive content.
- **Maintainability**: Knowledge entries and business rules should be updateable without changing application code, if the architecture allows.
- **Persistence**: PostgreSQL stores application data that requires persistence. LangGraph conversation/workflow state should recover after service restarts as configured; refund confirmation state must not exist only in process memory.
- **Language**: Gradio UI, AI input/output, demo policy documents, and error messages use English; original database fields and values are not translated. Portuguese support is not required in the first release.
- **Demo UI**: A single-application Gradio demo interface. A separate front end, elaborate visual design, or production-grade multi-tenant login experience is not required in the first release.

## 10. Acceptance Criteria

1. For questions clearly answered in `SRC-001`, the system provides an answer consistent with the clauses, cites clause numbers, and labels the policy as belonging to Shopee Malaysia. If the document does not answer the question, it says so and provides a fallback.
2. For a valid demo order number (for example, `ORD-1024`), `get_order_status()` returns data from PostgreSQL consistent with the answer and labels it historical/demo data.
3. For a missing order number or lookup tool failure, the system clearly reports that it cannot look up the order, does not fabricate a status, and does not expose other customers' information.
4. The refund workflow performs order lookup, policy retrieval, eligibility assessment, user confirmation, and simulated execution in sequence; each step is traceable.
5. No simulated refund runs without user confirmation; repeated confirmation/retries do not create duplicate refund records.
6. If an order is ineligible, the system refuses the simulated refund and explains the policy basis. If policy/order information is insufficient or conflicting, it enters human-review status.
7. A simulated refund does not modify raw Olist data, trigger any real payment interface, and is clearly identified to the user as a simulation.
8. When model, database, or retrieval services fail, the system provides safe recovery guidance and does not pretend the operation succeeded.
9. Sampling covers normal Q&A, unmatched orders, policy citations, prompt injection, refund confirmation, boundary eligibility, duplicate execution, and tool failures.

## 11. Dependencies and Open Questions

The business should provide the following information before scope is finalized:

1. **Policy document**: The initial RAG demo source is registered as `sources/SRC-001-shopee-my-returns-refunds-policy.txt`. It is a Shopee Malaysia platform-policy reference and does not represent Olist merchant rules. To simulate refund eligibility for a specific Olist seller/merchant later, provide that merchant's official policy or explicit demo rules.
2. **Refund eligibility rules**: Which conditions govern decisions (order time, delivery time, item condition/category, refund window, amount cap, etc.)? How should “received yesterday” be calculated from data fields?
3. **Simulated refund semantics**: What status is recorded after a simulated success? Should the simulated refund amount be displayed? Should it be calculated from the payment table?
4. **Demo order mapping**: Is `ORD-1024` a fixed test order number? Which Olist `order_id` should it map to, or should the project generate a synthetic order?
5. **Data preparation**: Is there already a copy of the original Olist CSV? Determine the initial schema, data import, and migration plan during technical design (PostgreSQL is already selected).
6. **Initial shipping answers**: Should the system only report order status and historical shipment/delivery timestamps, or calculate an estimated delivery date? Olist data cannot guarantee live tracking or an accurate ETA.
7. **Privacy fields**: It is recommended that customer names, addresses, and precise locations not be shown in chat. Is this confirmed?
8. **Human handoff**: When should human handoff be offered? Is the first release a local message demo or an integration with a real ticketing system?
9. **Language**: The first-release product UI, AI conversation, and demo policy documents all use English. Add Portuguese as a separate multilingual requirement if needed in the future.
10. **Priorities for later features**: What is the priority order for product Q&A, human handoff, promotions, and post-discount pricing?
11. **Remaining technical constraints**: Application stack, deployment environment, model/API, budget, or required integrations? (PostgreSQL and LangGraph are already confirmed.)

## 12. Execution Instructions for Claude Code

Before implementation, read this PRD and inspect the repository. First provide:

1. Current repository structure and reusable capabilities;
2. Key areas that conflict with this PRD or remain undecided;
3. An MVP technical design based on Gradio, PostgreSQL, and LangGraph, including data model, interface boundaries, and security handling;
4. A phased implementation plan with acceptance checkpoints for each phase.

First inspect and confirm the repository structure and the actual structure/relationships of the Olist CSV files. The stack is fixed as Gradio + PostgreSQL + LangGraph: Gradio provides the lightweight chat/demo UI; PostgreSQL stores imported Olist data and application persistence; LangGraph orchestrates conversations, tool calls, and the refund workflow, using a PostgreSQL-compatible persistent checkpointer (verify compatibility before implementation). Implement three testable vertical slices in the first release: (1) RAG Q&A with clause citations based on `SRC-001` registered in `sources/README.md`, clearly labeled as a Shopee Malaysia policy reference; (2) a read-only, parameterized PostgreSQL query through `get_order_status()`; and (3) an eligibility assessment based on clearly labeled demo rules, followed by a simulated refund workflow only after user confirmation. Gradio must show document citations, order results, and refund confirmation/results. Do not perform a simulated refund before confirmation. Treat `ORD-1024` as an explicitly configured demo alias or test fixture; do not assume it exists in the original Olist data. Do not present historical data as live data or connect to a real refund interface. Do not misrepresent `SRC-001` as Olist merchant policy; when an eligibility decision exceeds this source or facts are incomplete, return a human-review status. Evaluate product Q&A, human handoff, promotions, and post-discount price calculation later.
