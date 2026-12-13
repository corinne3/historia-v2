# ADR-001: Which agent frameworks, and why

Date: 2026-12-13. Status: accepted.

## Context

Historia v1 was a plain Python loop. v2 rebuilds it on standard tools, to compare.
Many frameworks overlap. Picking all of them would show nothing; each choice below answers a need of this project.

## Decision

| Need | Choice | Why this one |
|---|---|---|
| Workflow with loops, branching and a human pause that survives a restart | **LangGraph** | Explicit state graph, `interrupt` + checkpointers (SQLite) for human-in-the-loop, conditional edges for the review loop. |
| One interface for local and API models, structured output, fallbacks | **LangChain** (core + provider packages) | `with_structured_output`, `with_retry`, `with_fallbacks`; same code for Ollama, Anthropic and OpenAI. |
| Tracing, cost and latency per call, evaluation datasets | **Langfuse** | Open source, LangChain callback, free cloud tier; self-hostable later. |
| Local inference on CPU | **Ollama** | One command per model, quantized weights, OpenAI-style server. |

## Considered, not used here

- **LlamaIndex**: strongest for retrieval (indexing, chunking, query engines). Historia has no retrieval step: the story bible fits in the prompt. It would fit if the bible grew past the context window, or for a RAG project.
- **CrewAI, AutoGen**: role-based multi-agent conversations. Historia needs a fixed, auditable order of steps with a code-side pass/fail rule, which a graph expresses better than free agent dialogue.
- **Plain Python (v1)**: still a valid choice for a one-day build. v2 measures what the framework adds and costs.
