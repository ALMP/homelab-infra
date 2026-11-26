#!/usr/bin/env bash
# Pulls origin/main and redeploys the stack when there are new commits.
# Meant to run from cron; reports the result to the Telegram Alerts topic.
# Disable with: touch .deploy-disabled
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

exec 9>"$ROOT/.deploy.lock"
flock -n 9 || exit 0
[ -f .deploy-disabled ] && exit 0

env_value() {
  grep -E "^$1=" .env 2>/dev/null | tail -n1 | cut -d= -f2- | sed -e 's/^["'\'']//' -e 's/["'\'']$//'
}

notify() {
  local token chat thread
  token="$(env_value TELEGRAM_BOT_TOKEN)"
  chat="$(env_value TELEGRAM_ALLOWED_USER_ID)"
  thread="${ALERTS_THREAD_ID:-$(env_value ALERTS_THREAD_ID)}"
  thread="${thread:-840013}"
  [ -n "$token" ] && [ -n "$chat" ] || return 0
  local args=(--data-urlencode "chat_id=$chat" --data-urlencode "text=$1")
  [ -n "$thread" ] && args+=(--data-urlencode "message_thread_id=$thread")
  curl -s -o /dev/null -K - "${args[@]}" <<< "url = \"https://api.telegram.org/bot${token}/sendMessage\"" || true
}

fail() {
  echo "$(date -Is) FAILED $NEW: $1"
  echo "$NEW" > .deploy-failed
  notify "[deploy] FAILED ${NEW:0:7}: $1"
  exit 1
}

git fetch -q origin main || exit 0
OLD="$(git rev-parse HEAD)"
NEW="$(git rev-parse origin/main)"
[ "$OLD" = "$NEW" ] && exit 0
[ -f .deploy-failed ] && [ "$(cat .deploy-failed)" = "$NEW" ] && exit 0

echo "$(date -Is) deploying $OLD -> $NEW"
git diff --quiet HEAD || fail "local changes in the working tree"
git merge -q --ff-only origin/main || fail "git merge --ff-only"

scripts/backup-postgres.sh >/dev/null || fail "pre-deploy backup"
docker compose up -d --build --remove-orphans || fail "docker compose up"
docker compose exec -T prometheus promtool check config /etc/prometheus/prometheus.yml || fail "Prometheus config validation"
docker compose exec -T alertmanager amtool check-config /etc/alertmanager/alertmanager.yml || fail "Alertmanager config validation"
curl -fsS -o /dev/null -X POST http://127.0.0.1:9090/-/reload || fail "Prometheus config reload"
curl -fsS -o /dev/null -X POST http://127.0.0.1:9093/-/reload || fail "Alertmanager config reload"
docker compose exec -T ai-api alembic upgrade head || fail "alembic upgrade"

sleep 10
if docker compose ps --format '{{.Name}} {{.Status}}' | grep -Eqi 'exited|restarting|unhealthy'; then
  fail "a container is not running"
fi

rm -f .deploy-failed
echo "$(date -Is) deployed $NEW"
notify "[deploy] OK ${NEW:0:7}: $(git log -1 --format=%s)"
