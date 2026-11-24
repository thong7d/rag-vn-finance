FROM ghcr.io/astral-sh/uv@sha256:4a1f3666816dafadd20ceb71eac9a7d56d7ef30279f7d64048519ab901ada336 AS uv

FROM python:3.11.18-slim-trixie@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535 AS base
# The official digest predates the current security archive. Pin the remaining
# selected binary upgrades explicitly; fail if those versions are unavailable.
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --only-upgrade \
        libc-bin=2.41-12+deb13u5 \
        libc6=2.41-12+deb13u5 \
        libssl3t64=3.5.9-1~deb13u1 \
        openssl=3.5.9-1~deb13u1 \
        openssl-provider-legacy=3.5.9-1~deb13u1 \
        zlib1g=1:1.3.dfsg+really1.3.1-1+deb13u1 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS dependencies
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-group pipeline --no-group gpu

FROM base AS runtime
# The runtime uses its frozen venv; global installers (including vendored copies)
# and setuid/setgid executables are unnecessary for serving or migrations.
RUN rm -rf /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/ensurepip \
    && rm -f /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.11 \
    && find /usr/bin /usr/sbin -type f -perm /6000 -exec chmod a-s {} + \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/backend:/app" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME="/tmp/huggingface"
COPY --from=dependencies /app/.venv /app/.venv
COPY pyproject.toml uv.lock ./
COPY backend ./backend
COPY rag_release ./rag_release
ARG VCS_REF=""
# A failed/missing source identity must fail the image build. No deployment
# manifest or credential enters this metadata; the lock hash is computed here.
RUN python -m rag_release.build_identity --git-commit "$VCS_REF" \
    --lock /app/uv.lock --output /app/build-info.json
LABEL org.opencontainers.image.source="https://github.com/thong7d/rag-vn-finance" \
      org.opencontainers.image.revision="$VCS_REF"
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=2).close()"]
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --no-proxy-headers"]
