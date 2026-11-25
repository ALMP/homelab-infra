#!/usr/bin/env bash
# Dumps the ai_lab database to backups/ and keeps the newest N files.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKUP_DIR="${BACKUP_DIR:-$ROOT/backups}"
KEEP="${BACKUP_KEEP:-14}"
FILE="$BACKUP_DIR/ai_lab_$(date +%Y%m%d_%H%M%S).dump"

mkdir -p "$BACKUP_DIR"
cd "$ROOT"

docker compose exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > "$FILE.tmp"
mv "$FILE.tmp" "$FILE"
chmod 600 "$FILE"

ls -1t "$BACKUP_DIR"/ai_lab_*.dump | tail -n +"$((KEEP + 1))" | xargs -r rm --
echo "Backup created: $FILE ($(du -h "$FILE" | cut -f1))"
