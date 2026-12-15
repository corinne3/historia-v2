# Historia v2: the same agents, on open-weight models and a laptop CPU

Historia writes the next chapter of an illustrated serial letter for a child who does not like reading. The child is the hero, picks what happens next, and reads the hero's lines aloud.

[Historia v1](https://github.com/corinne3/hackathon-TSH) was built in one day at the Hypersphere hackathon (Toulouse, 12 Dec 2026): a plain Python loop over Claude, GPT and image APIs, about 1.45 EUR and 12 minutes per chapter, measured on one chapter.

v2 asks three questions:

1. **Orchestration.** What does LangGraph bring over a hand-written loop (state, retries, human-in-the-loop that survives a restart)?
2. **Observability.** Can every call be traced (tokens, latency, cost) with Langfuse?
3. **API vs open weights.** On a CPU-only laptop with 8 GB of RAM, what do we lose in quality, and gain in cost? Measured on an evaluation set, not on one chapter.

> Story content and prompts are in French: the letters are written for French-speaking children. The heroes are fictional and come from the hackathon brief.

Why these tools and not others (LlamaIndex, CrewAI…): [ADR-001](docs/adr-001-frameworks.md).

## Workflow

```mermaid
flowchart LR
    load --> planner --> writer --> adapter --> reviewer
    reviewer -- "fails, rounds left" --> planner & writer & adapter
    reviewer -- "passes, or out of rounds" --> human{{"human review<br/>(interrupt)"}}
    human -- revise --> writer
    human -- "approve / reject" --> save
```

- **planner**: what happens in the chapter, following the child's choice and the story bible.
- **writer**: the chapter, split between the parent's narration and the child's lines.
- **adapter**: fits the reading level, using measures computed by code (sentence length, Manulex word frequency per school grade, share of text read by the child).
- **reviewer**: a model of another family scores 6 criteria and names which agent must fix what. Code, not the model, computes the weighted average and the pass/fail decision. At most 2 corrections.
- **code checks** (`checks.py`): repeated sentences, grouped illustrations, unknown speakers, a cliffhanger written twice. Each one caps the matching score. Why: on the first real local run, the 3B reviewer gave 5/5 on every criterion to a chapter with all four faults.
- **human review**: the graph stops (`interrupt`) and waits for a parent. State is saved in SQLite, so the answer can come hours later, from another process.

## Profiles

`profiles.toml` maps each role to a main model and its fallbacks (LangChain `with_fallbacks`, plus one retry on malformed JSON).

| Profile | Planner / writer | Adapter | Reviewer |
|---|---|---|---|
| `local` | Ollama `qwen3:4b` | Ollama `qwen3:4b` | Ollama `llama3.2:3b` |
| `api` | Claude Sonnet 5.5 → GPT-5.5 | Claude Haiku 5.5 → local | GPT-5.5 → Claude Sonnet 5.5 |
| `hybrid` | local | local | GPT-5.5 → local |

## Run it

Needs [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/).

```sh
ollama pull qwen3:4b
ollama pull llama3.2:3b
uv sync
cp .env.example .env            # add keys for the api profile and Langfuse, if any
sh scripts/download_manulex.sh  # optional: rare-word measure (CC BY-NC-SA 3.0, not committed)

uv run historia run data/stories/leo 4 --profile local
uv run historia resume <thread_id> approve        # or: revise "more suspense" / reject
uv run pytest -q                                  # no model needed
```

On a CPU, one chapter takes 10 to 30 minutes. The console prints each model call as it starts and ends. `OLLAMA_NUM_PREDICT` (default 3072) caps an answer, and `OLLAMA_TIMEOUT_S` (default 1200) stops a call that hangs, so the retry or the fallback takes over.

## Docker

On the 8 GB development laptop, everything runs natively and tracing uses Langfuse Cloud: a self-hosted Langfuse needs about 16 GB on its own. A `Dockerfile` and a `docker-compose.yml` (app + Ollama) are provided for a server. Details and reasons: [docs/deployment.md](docs/deployment.md).

## Evaluation

`eval/requests.jsonl` holds 24 requests: 4 fictional heroes from CP to CM1, first chapters and a chapter 4 with a story bible, different choices, free ideas and reading feedback.

```sh
uv run historia-eval run --profile local        # resumable, one JSON per case in runs/eval/
uv run historia-eval run --profile api
uv run historia-eval judge --model openai:gpt-5.5  # one judge for all chapters
uv run historia-eval report
```

Measured per profile: crash rate, pass rate (first try and after corrections), correction rounds, malformed JSON answers, fallbacks, reading-level targets hit (length, sentence length, share read by the child), Manulex rare-word ratio, minutes and euros per chapter. Each profile's reviewer is a different model, so quality is compared with the same judge for every chapter.

## Results (December 2026)

Measured on the development laptop: Intel Core i5-1155G7, 8 GB of RAM, no GPU, `local` profile (qwen3:4b writes, llama3.2:3b reviews), traced in Langfuse Cloud.

**5 chapters of the evaluation set** (CP level, chapter 4 of Léo's story):

| Crashed | Bad JSON | Passed by the local reviewer | At the target length | Correction rounds | Minutes per chapter | EUR per chapter |
|---|---|---|---|---|---|---|
| 0 % | 0 | 80 % | **0 %** | 1.4 | 44 | 0 |

For reference, Historia v1 on APIs (Claude Sonnet and Haiku, GPT reviewer, image models): about 12 minutes and 1.45 EUR per chapter, text and images, measured on one chapter.

What we learned:

1. **The orchestration held.** No crash and no malformed answer left unhandled in 5 chapters. When a review step crashed during development, the SQLite checkpoint let the run restart from that step instead of redoing 15 minutes of writing.
2. **A 3B reviewer approves almost everything.** It passed 80 % of the chapters while none reached the target length (about 170 words for at least 200 to 250). On the first chapter, it gave 5/5 on all six criteria to a text with repeated sentences, grouped illustrations and the hero called "hero". Checks that code can do (length, repetition, names, layout) now cap the review scores: a small model should not be the judge of what a program can measure.
3. **On 8 GB, memory is the bottleneck, not compute.** With the writing and the review model loaded together, Windows swapped to disk and generation fell from about 2.7 to 0.2 tokens per second. The review-only model is now unloaded after each call.
4. **Local is free but slower, and weaker.** About 40 minutes is fine for a letter sent once a week and written overnight; not for a chat. Quality needs a stronger judge before letters reach children.

Limits, stated plainly: 5 chapters of one hero, one grade, so no statistics. The other 19 requests, the API profile on the same set, the same-judge re-scoring and the local illustrations were not run: on this laptop, one more profile means two or three more nights. Everything needed is in the repository (`historia-eval run --profile api`, `historia-eval judge`).

## Scope and status

The project is complete for its scope: build the architecture and measure it on a CPU-only laptop. The longer runs listed below were left out on purpose (several nights of CPU each).

| Step | State |
|---|---|
| LangGraph workflow, review loop, human review with SQLite checkpoints, retry after a crash | done, run on real models |
| LangChain structured output, retries and fallbacks per provider | done |
| Langfuse tracing and evaluation scores | done, Langfuse Cloud |
| Code checks that cap the review | done |
| Evaluation set (24 requests), runner, same-judge re-scoring, report | done; 5 requests run in `local` |
| API vs local on the same set | ready to run, not run |
| Docker image and compose file for a server | image built and tested; compose file provided for a server with 16 GB of RAM or more |
| Local illustrations (SD-Turbo, CPU) | out of scope |

## Credits

Prompts, data schemas and reading metrics come from Historia v1, built by our hackathon team, MIT License. Manulex: Lété, Sprenger-Charolles and Colé (2004), CC BY-NC-SA 3.0.
