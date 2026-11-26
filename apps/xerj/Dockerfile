FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS download
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/xerj.tar.gz \
    https://github.com/xerj-org/xerj/releases/download/v1.0.0-rc.105/xerj-1.0.0-rc.105-aarch64-unknown-linux-musl.tar.gz \
    && echo "691f1bab98cf35ecca1ccc658cec81ffc195e6bb7c363c92c38c11d0bea6c027  /tmp/xerj.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/xerj.tar.gz -C /tmp xerj-1.0.0-rc.105-aarch64-unknown-linux-musl/xerj

FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 xerj \
    && useradd --system --uid 10001 --gid xerj --home-dir /data xerj \
    && mkdir -p /data /app && chown xerj:xerj /data /app
COPY --from=download /tmp/xerj-1.0.0-rc.105-aarch64-unknown-linux-musl/xerj /usr/local/bin/xerj
COPY entrypoint.sh /usr/local/bin/xerj-entrypoint
USER xerj
ENV HOME=/data
WORKDIR /app
ENTRYPOINT ["bash", "/usr/local/bin/xerj-entrypoint"]
