#!/usr/bin/env python3
"""Notify the Telegram Alerts topic when OpenRouter credits reach $1."""

import json
import os
import re
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
ALERTMANAGER_CONFIG = ROOT / "monitoring" / "alertmanager" / "alertmanager.yml"
STATE_FILE = ROOT / ".openrouter-credit-alerted"
LOCK_FILE = ROOT / ".openrouter-credit-alert.lock"
THRESHOLD = Decimal("1.00")
OPENROUTER_CREDITS_URL = "https://openrouter.ai/api/v1/credits"
TELEGRAM_API_URL = "https://api.telegram.org"


class AlertCheckError(Exception):
    """A safe-to-report error during a balance check or notification."""


def _read_env_values(path):
    try:
        info = path.stat()
        if not path.is_file():
            raise AlertCheckError("environment file is not a regular file")
        if os.name != "nt" and info.st_mode & 0o077:
            raise AlertCheckError("environment file permissions must be 600")
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AlertCheckError("could not read environment file") from exc

    values = {}
    required = {"OPENROUTER_MANAGEMENT_KEY", "TELEGRAM_BOT_TOKEN"}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if name not in required:
            continue
        if name in values:
            raise AlertCheckError(f"duplicate {name} setting")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if not value or any(ord(char) < 33 or ord(char) > 126 for char in value):
            raise AlertCheckError(f"invalid {name} setting")
        values[name] = value

    missing = required - values.keys()
    if missing:
        raise AlertCheckError(f"missing {', '.join(sorted(missing))} setting")
    if not re.fullmatch(r"\d+:[A-Za-z0-9_-]+", values["TELEGRAM_BOT_TOKEN"]):
        raise AlertCheckError("invalid TELEGRAM_BOT_TOKEN setting")
    return values


def _read_alert_destination(path):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AlertCheckError("could not read Alertmanager configuration") from exc

    fields = {}
    for name in ("chat_id", "message_thread_id"):
        matches = [
            match.group(1)
            for line in lines
            if (match := re.fullmatch(rf"\s*{name}:\s*(-?\d+)\s*", line))
        ]
        if len(matches) != 1:
            raise AlertCheckError(f"expected one {name} in Alertmanager configuration")
        fields[name] = matches[0]
    return fields["chat_id"], fields["message_thread_id"]


def _read_json_response(request, opener=urlopen):
    try:
        with opener(request, timeout=15) as response:
            payload = response.read(65537)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise AlertCheckError("remote request failed") from exc
    if len(payload) > 65536:
        raise AlertCheckError("remote response was too large")
    try:
        return json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AlertCheckError("remote response was not valid JSON") from exc


def get_remaining_credits(management_key, opener=urlopen):
    request = Request(
        OPENROUTER_CREDITS_URL,
        headers={"Authorization": f"Bearer {management_key}"},
    )
    result = _read_json_response(request, opener)
    try:
        data = result["data"]
        total_credits = Decimal(str(data["total_credits"]))
        total_usage = Decimal(str(data["total_usage"]))
    except (KeyError, TypeError, InvalidOperation, ValueError) as exc:
        raise AlertCheckError(
            "OpenRouter response did not contain valid credit totals"
        ) from exc
    if not total_credits.is_finite() or not total_usage.is_finite():
        raise AlertCheckError(
            "OpenRouter response did not contain finite credit totals"
        )
    return total_credits - total_usage


def send_alert(token, chat_id, thread_id, remaining, opener=urlopen):
    message = (
        f"OpenRouter credits are low: ${remaining:.2f} remaining "
        f"(alert threshold: ${THRESHOLD:.2f})."
    )
    request = Request(
        f"{TELEGRAM_API_URL}/bot{token}/sendMessage",
        data=urlencode(
            {
                "chat_id": chat_id,
                "message_thread_id": thread_id,
                "text": message,
            }
        ).encode("ascii"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    result = _read_json_response(request, opener)
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise AlertCheckError("Telegram did not accept the alert")


def _write_state(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix=f"{path.name}.", dir=path.parent)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as state:
            state.write("alerted\n")
            state.flush()
            os.fsync(state.fileno())
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.unlink(temporary_path)
        except OSError:
            pass
        raise


def check_and_alert(env_file, alertmanager_config, state_file, opener=urlopen):
    values = _read_env_values(env_file)
    chat_id, thread_id = _read_alert_destination(alertmanager_config)
    remaining = get_remaining_credits(values["OPENROUTER_MANAGEMENT_KEY"], opener)

    if remaining <= THRESHOLD:
        if state_file.exists():
            return "already-alerted"
        send_alert(values["TELEGRAM_BOT_TOKEN"], chat_id, thread_id, remaining, opener)
        _write_state(state_file)
        return "alert-sent"

    if state_file.exists():
        state_file.unlink()
    return "above-threshold"


def main():
    try:
        import fcntl

        with LOCK_FILE.open("a", encoding="utf-8") as lock:
            os.chmod(LOCK_FILE, 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = check_and_alert(ENV_FILE, ALERTMANAGER_CONFIG, STATE_FILE)
        if result == "alert-sent":
            print("OpenRouter low-credit alert sent.")
        return 0
    except BlockingIOError:
        return 0
    except (AlertCheckError, OSError) as exc:
        print(
            f"OpenRouter credit check failed ({type(exc).__name__}).", file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
