# Raspberry Pi AI Home Lab

Personal self-hosted environment for AI experiments, automation, and developer infrastructure.

## Current services

- **n8n** — workflow automation
- **Uptime Kuma** — service monitoring
- **Tailscale** — private remote access
- **Docker Compose** — container orchestration

## Infrastructure

- Raspberry Pi 4 (4 GB RAM)
- Debian GNU/Linux 13 (Trixie)
- Docker Engine
- Docker Compose

## PostgreSQL backups

```bash
scripts/backup-postgres.sh                       # dump to backups/, keeps the last 14
scripts/restore-postgres.sh backups/<file>.dump  # restore (asks for confirmation)
```

Daily backup via cron (`crontab -e`):

```cron
0 3 * * * /opt/homelab/scripts/backup-postgres.sh >> /opt/homelab/backups/backup.log 2>&1
```

## Project structure

```text
homelab-infra/
├── compose.yaml
├── .gitignore
└── README.md


