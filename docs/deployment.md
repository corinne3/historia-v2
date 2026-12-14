# Deployment: laptop vs server

## Where things run on the development laptop

The measurements in this repository come from a Windows laptop: Intel Core i5-1155G7 (4 cores), 8 GB of RAM, no GPU. About 7 GB are already in use by Windows and everyday apps.

| Component | How it runs | Why |
|---|---|---|
| Historia (Python) | natively, with `uv` | No container layer between the code and the CPU. |
| Models | Ollama for Windows, natively | Ollama uses the CPU directly. In Docker Desktop, it would run inside the WSL2 virtual machine, which reserves its own share of the 8 GB. |
| Tracing | **Langfuse Cloud** (free Hobby plan, no credit card) | See below. |

### Why Langfuse Cloud, not self-hosted, on this laptop

Langfuse can be self-hosted with Docker Compose, and that was the first plan. But a self-hosted Langfuse is six services: the web app, a worker, PostgreSQL, ClickHouse, Redis and MinIO. The Langfuse documentation recommends **at least 4 cores and 16 GiB of memory** for that setup ([docker-compose guide](https://langfuse.com/self-hosting/deployment/docker-compose)).

On an 8 GB laptop that already uses 7 GB, there would be no memory left for the 4B model that writes the chapter (about 3 GB loaded). The code does not change between the two options: only `LANGFUSE_BASE_URL` in `.env` points to the cloud or to a self-hosted instance.

Trade-off accepted: traces (prompts and fictional story text, no personal data) are stored by Langfuse in the EU region.

## Server setup with Docker (16 GB of RAM or more)

`Dockerfile` builds the app image; `docker-compose.yml` runs it next to an Ollama container.

```sh
cp .env.example .env
docker compose up -d ollama
docker compose exec ollama ollama pull qwen3:4b
docker compose exec ollama ollama pull llama3.2:3b
docker compose run --rm historia historia run data/stories/leo 4 --profile local
docker compose run --rm historia historia-eval run --profile local
```

Run outputs and checkpoints are written to `./runs` on the host. For self-hosted tracing, start Langfuse with its own compose file on the same server and set `LANGFUSE_BASE_URL` to it.

With a GPU, add the GPU reservation to the `ollama` service: the rest does not change.

Status: the app image is built and tested (`historia --help`, `historia-eval report`). The full compose stack has not been run end to end yet.
