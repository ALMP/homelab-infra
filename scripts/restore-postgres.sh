#!/usr/bin/env bash
# Restores a dump into the ai_lab database, replacing existing objects.
# Usage: scripts/restore-postgres.sh backups/ai_lab_YYYYMMDD_HHMMSS.dump
set -euo pipefail

if [ $# -ne 1 ] || [ ! -f "$1" ]; then
  echo "Usage: $0 <dump-file>" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

read -r -p "This overwrites the current database with $1. Continue? [y/N] " answer
[ "$answer" = "y" ] || exit 1

docker compose exec -T postgres sh -c \
  'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists --no-owner' < "$1"
echo "Restore finished."
