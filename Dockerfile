# Historia v2 app image. Models run in Ollama (another container) or behind an API.
FROM python:3.12-slim

RUN pip install --no-cache-dir "uv>=0.11,<0.12"
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY profiles.toml ./
COPY data ./data
COPY eval ./eval
RUN uv sync --frozen --no-dev

RUN useradd --create-home historia && mkdir -p runs && chown -R historia /app
USER historia

ENTRYPOINT ["uv", "run", "--no-sync"]
CMD ["historia", "--help"]
