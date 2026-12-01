# Raspberry Pi AI Home Lab

Personal self-hosted environment for AI experiments, automation, and developer infrastructure.

## Current services

- **n8n** — workflow automation
- **Uptime Kuma** — service monitoring
- **Prometheus + Alertmanager + Grafana** — metrics, alerting and dashboards (node-exporter for the host, cAdvisor for containers)
- **Tailscale** — private remote access
- **Docker Compose** — container orchestration

## Infrastructure

- Raspberry Pi 4 (4 GB RAM)
- Debian GNU/Linux 13 (Trixie)
- Docker Engine
- Docker Compose

## Image versions

Images are pinned by version tag and digest (`tag@sha256:...`) in `compose.yaml` and `apps/ai-api/Dockerfile`.
To update one: pull the new tag, read its digest (`docker image inspect <image> --format '{{index .RepoDigests 0}}'`),
update the file, then run `docker compose up -d`. Make a backup first (`scripts/backup-postgres.sh`).

## PostgreSQL backups

```bash
scripts/backup-postgres.sh                       # dump to backups/, keeps the last 14
scripts/restore-postgres.sh backups/<file>.dump  # restore (asks for confirmation)
```

Daily backup via cron (`crontab -e`):

```cron
0 3 * * * /opt/homelab/scripts/backup-postgres.sh >> /opt/homelab/backups/backup.log 2>&1
```

## Monitoring

Grafana (`127.0.0.1:3000`), Prometheus (`127.0.0.1:9090`) and Alertmanager (`127.0.0.1:9093`) listen only on localhost;
open them through an SSH tunnel (`ssh -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 -L 9093:127.0.0.1:9093 <pi>`).
Grafana needs `GRAFANA_ADMIN_PASSWORD` in `.env`. The Prometheus
datasource is provisioned from `monitoring/`; import community dashboards by ID in Grafana
(Node Exporter Full: 1860, cAdvisor: 14282). Metrics are kept for 30 days. Prometheus evaluates alerts for host
memory, root disk space, CPU temperature, system load and container memory; Alertmanager sends firing and resolved
notifications to the Telegram Alerts topic. Its bot token comes from the existing `TELEGRAM_BOT_TOKEN` in `.env`
and is mounted as a Compose secret. Alertmanager is available locally on port 9093 for troubleshooting.

## Auto-deploy

`scripts/deploy.sh` fetches `origin/main` and, if there are new commits, fast-forwards the checkout, takes a
database backup, runs `docker compose up -d --build`, applies Alembic migrations and posts the result to the
Telegram Alerts topic (thread `ALERTS_THREAD_ID`, default 840013). A failed deploy is reported once and not
retried for the same commit. Run it from cron:

```cron
*/5 * * * * /opt/homelab/scripts/deploy.sh >> /opt/homelab/deploy.log 2>&1
```

Pause auto-deploy with `touch /opt/homelab/.deploy-disabled`, resume by deleting the file. Require the CI checks
on `main` (branch protection) so only green commits get merged and deployed.

## OpenRouter credit alert

The credit check runs hourly and sends one notification to the Telegram Alerts topic when the
remaining OpenRouter balance is at or below $1. It rearms after the balance rises above $1. The check uses
OpenRouter's `GET /api/v1/credits` endpoint, which requires an **organization-scoped read-only Management API
key**; read-only keys can still read organization management data, so create and rotate this key carefully.
Never use an inference API key for this check.

Create the key in [OpenRouter Management Keys](https://openrouter.ai/settings/management-keys), then add it
to the private `.env` file and restrict the file permissions:

```dotenv
OPENROUTER_MANAGEMENT_KEY=<organization-scoped read-only management key>
```

```bash
chmod 600 /opt/homelab/.env
```

Add the scheduled check to the Pi user's crontab (`crontab -e`):

```cron
0 * * * * cd /opt/homelab && /usr/bin/python3 scripts/check-openrouter-credits.py >> /opt/homelab/openrouter-credit.log 2>&1
```

The script reads the existing `TELEGRAM_BOT_TOKEN` from `.env` and reuses the Alerts chat and thread in
`monitoring/alertmanager/alertmanager.yml`. It does not print credentials or API response bodies. A local
state file prevents repeated low-balance messages; it is cleared automatically when the balance recovers.

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs on every pull request and push to `main`: Ruff format and lint,
pytest for `apps/ai-api`, and `docker compose config` validation. Dependabot checks Docker images, GitHub Actions,
and Python dependencies weekly and opens update pull requests. Review and merge those only after CI passes; the Pi
deploys merged changes on its next scheduled pull. CI and Dependabot run on GitHub-hosted infrastructure, so they
use no resources on the Pi.

## Conversation memory

The Telegram bot keeps the last `CONVERSATION_HISTORY_MESSAGES` (default 20, 0 disables) messages of each
topic in the `conversation_messages` table and sends them to the model as context. `/reset` (or `/new`)
clears the current topic. The model chosen with `/model` is stored per topic in `chat_settings`; topics
without a choice use `DEFAULT_AI_MODEL` (default `deepseek/deepseek-v4-flash`). After pulling a version that adds a migration, apply it:
`docker compose exec ai-api alembic upgrade head`.
Markdown replies are rendered as Telegram HTML; headings, emphasis, links, lists and code blocks are
formatted, while tables are converted to readable text rows. Raw HTML and non-HTTP links are not passed
through as markup. Final answers include 👍/👎 buttons for manual feedback; the first rating is stored
with the corresponding AI request, shown on the message, and the buttons are removed. If the message
cannot be edited, the rating is sent separately and cannot be changed by pressing an old button.

## MCP connections

The AI API can connect to configured MCP servers over Streamable HTTP or stdio. With no `MCP_SERVERS`
setting, no MCP connections or subprocesses are started. Configure up to eight servers as a JSON array
in the private `.env` file:

```dotenv
MCP_SERVERS='[{"transport":"streamable-http","name":"example","url":"https://mcp.example.com/mcp","headers":{"Authorization":"Bearer YOUR_TOKEN"}}]'
```

For stdio, set `transport` to `stdio` and provide `command`, optional `args`, and optional `env`. The
command runs inside the `ai-api` container as its unprivileged `app` user, so it must already be installed
there. Only environment entries explicitly listed in `env` are passed to that subprocess. Use only trusted
MCP servers and never commit credentials. Before running MCP tools, the agent shows its proposed plan and
waits for confirmation; use the Telegram buttons or `/approve <id>` and `/deny <id>`. After a
button is pressed, the message shows the decision and the buttons are removed. After plan approval,
tools still require their own
confirmation unless explicitly allowlisted. Add a tool's fully qualified name to `MCP_AUTO_TOOLS` only after
verifying that it is read-only, for example `MCP_AUTO_TOOLS='["catalog/search"]'`. After configuring
servers, restart `ai-api`; inspect
connection status and discovered tool schemas at
`http://127.0.0.1:8000/api/v1/mcp/servers` through a local or SSH tunnel. The Telegram agent can select
discovered tools; calls outside the read-only allowlist pause for `/approve <id>` or can be cancelled with
`/deny <id>`. The confirmation message includes the tool description and arguments. Pending approvals expire
after ten minutes and are cleared if `ai-api` restarts. The agent may make at most three MCP calls per user
message. When MCP tools are available, Telegram answers include an application-generated summary of tools
called, or indicate that none were called. `returned` means the tool returned a response, not that its
contents or the model's answer were verified. The AI request history stores only tool names and statuses,
not arguments or results.

For public information, the agent can propose `web/search` via OpenRouter's Exa web plugin. It
requires a separate approval even after plan approval; the displayed query is sent to OpenRouter and
Exa. Avoid putting private or sensitive information in search queries. Searches consume credits
(Exa Auto is $0.007 per request plus model usage at the time of writing); pricing can change.
Only the query is sent in the search request, not the conversation history. The model receives
search results as untrusted data and should cite sources. XERJ searches local indexes, not the web.
To prevent bypassing approval, `:online` model variants cannot be selected.

### Optional XERJ search

XERJ is disabled by default. To enable the ARM64 Raspberry Pi deployment, add the following to the
private `.env` on the Pi (preserve any other configured MCP servers/tools rather than overwriting them).
First generate a unique 256-bit token with `openssl rand -hex 32`, then replace both `TOKEN` occurrences
with that same 64-character lowercase hex output. Do not use the example literally, reuse a password,
commit the token, or share it. The container refuses missing or malformed tokens.

```dotenv
COMPOSE_FILE=compose.yaml:compose.xerj.yaml
XERJ_MCP_TOKEN=TOKEN
MCP_SERVERS='[{"transport":"streamable-http","name":"xerj","url":"http://xerj:9330/mcp","headers":{"Authorization":"Bearer TOKEN"}}]'
MCP_AUTO_TOOLS='["xerj/xerj_search"]'
```

Protect `.env` with `chmod 600 .env`. The `COMPOSE_FILE` setting also makes the existing auto-deploy
script retain the opt-in deployment. Run `docker compose config -q`, then
`docker compose up -d --build`. Wait for `xerj` to become healthy and check the MCP status endpoint
described above. The AI API waits for XERJ on initial startup; if a connection is later lost, restart
`ai-api` with `docker compose restart ai-api` to reconnect.

The pinned [v1.0.0-rc.105 ARM64 release](https://github.com/xerj-org/xerj/releases/tag/v1.0.0-rc.105)
archive is checked against its SHA-256 during the image build. XERJ runs as an unprivileged user with
a 512 MiB memory limit and a persistent `homelab_xerj_data` volume. Its node API stays on container
loopback; only the token-protected MCP HTTP endpoint is reachable on an internal Docker network shared
with `ai-api`. No XERJ ports are published, feedback is disabled, and the HTTP endpoint exposes
upstream's read-only tools. Only `xerj/xerj_search` is automatically approved; the other available
tools still require approval. The bearer token travels unencrypted inside that Docker network: do not
attach untrusted containers to it. Do not configure external rerank providers for private data.
Search results sent to the AI model can leave the Pi through the configured model provider.

To index a **copy** of the repository README as a small first corpus:

```bash
docker compose exec xerj mkdir -p /tmp/xerj-input
docker compose exec -T xerj sh -c 'cat > /tmp/xerj-input/README.md' < README.md
docker compose exec xerj sh -c 'export XERJ_API_KEY="$(cat /data/admin.key)"; exec xerj autoindex /tmp/xerj-input --url http://127.0.0.1:9200'
```

Only copy data you intend to index; `/tmp` is temporary and is cleared on container recreation,
while indexed data persists in the volume. Keep the data directory out of indexed source trees.
To disable XERJ, remove `COMPOSE_FILE`, `XERJ_MCP_TOKEN` and the XERJ entries in `MCP_SERVERS` and
`MCP_AUTO_TOOLS` from `.env`, then run `docker compose up -d --remove-orphans`. The named volume is
retained; back it up separately from PostgreSQL if the index must be preserved.

### Optional weather tool

The bundled read-only `weather/get_weather` MCP tool uses Open-Meteo for current conditions and a
seven-day forecast, including today. It defaults to Krakow, Lesser Poland, and can look up another city.
Ambiguous names require a country or region. Current conditions are model-based, not live station
observations. City names and coordinates are sent to Open-Meteo; check its usage terms before enabling.

To enable it, append this object to the existing `MCP_SERVERS` JSON array in the private `.env` file
without removing XERJ or any other server:

```json
{"transport":"stdio","name":"weather","command":"/usr/local/bin/python","args":["-m","app.mcp.weather"]}
```

Add `"weather/get_weather"` to the existing `MCP_AUTO_TOOLS` array to allow automatic read-only
weather queries; otherwise each call requires approval. To change the default city, add an `env` object
to the weather server entry, for example `"env":{"WEATHER_DEFAULT_LOCATION":"Berlin, Germany"}`.
The weather default is independent of `USER_LOCATION`; keep both consistent if changing location.
After updating `.env`, use `docker compose config -q` and `docker compose up -d --build ai-api`, then
check the MCP status endpoint. The tool runs as an unprivileged subprocess of `ai-api`, not a new
container; disabling it requires removing its entry and allowlist item and recreating `ai-api`.

## Project structure

```text
homelab-infra/
├── compose.yaml
├── .gitignore
└── README.md


