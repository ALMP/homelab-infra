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
MCP servers and never commit credentials. All discovered tools require approval by default. To automatically
run a tool, add its fully qualified name to `MCP_AUTO_TOOLS` only after verifying that it is read-only, for
example `MCP_AUTO_TOOLS='["catalog/search"]'`. After configuring servers, restart `ai-api`; inspect
connection status and discovered tool schemas at
`http://127.0.0.1:8000/api/v1/mcp/servers` through a local or SSH tunnel. The Telegram agent can select
discovered tools; calls outside the read-only allowlist pause for `/approve <id>` or can be cancelled with
`/deny <id>`. The confirmation message includes the tool description and arguments. Pending approvals expire
after ten minutes and are cleared if `ai-api` restarts. The agent may make at most three MCP calls per user
message.

## Project structure

```text
homelab-infra/
├── compose.yaml
├── .gitignore
└── README.md


