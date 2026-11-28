import importlib.util
import json
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "check-openrouter-credits.py"
SPEC = importlib.util.spec_from_file_location("openrouter_credit_alert", SCRIPT)
alert = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(alert)


class FakeResponse:
    def __init__(self, value):
        self.payload = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit):
        return self.payload


class FakeOpener:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def __call__(self, request, timeout):
        assert timeout == 15
        self.requests.append(request)
        return FakeResponse(next(self.responses))


def write_config(tmp_path, balance, state_exists=False):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_MANAGEMENT_KEY=management-secret\nTELEGRAM_BOT_TOKEN=123456:telegram-token\n",
        encoding="utf-8",
    )
    if os.name != "nt":
        env_file.chmod(0o600)
    alertmanager_config = tmp_path / "alertmanager.yml"
    alertmanager_config.write_text(
        "chat_id: 283111387\nmessage_thread_id: 840013\n",
        encoding="utf-8",
    )
    state_file = tmp_path / ".alerted"
    if state_exists:
        state_file.write_text("alerted\n", encoding="utf-8")
    credits = {"data": {"total_credits": "10", "total_usage": str(10 - balance)}}
    return env_file, alertmanager_config, state_file, credits


def test_sends_alert_at_exact_threshold_and_deduplicates(tmp_path):
    env_file, config, state, credits = write_config(tmp_path, balance=1)
    telegram = {"ok": True, "result": {"message_id": 1}}
    opener = FakeOpener([credits, telegram])

    assert alert.check_and_alert(env_file, config, state, opener) == "alert-sent"
    assert state.read_text(encoding="utf-8") == "alerted\n"
    assert len(opener.requests) == 2
    assert b"chat_id=283111387" in opener.requests[1].data
    assert b"message_thread_id=840013" in opener.requests[1].data
    assert b"%241.00+remaining" in opener.requests[1].data

    opener = FakeOpener([credits])
    assert alert.check_and_alert(env_file, config, state, opener) == "already-alerted"
    assert len(opener.requests) == 1


def test_clears_deduplication_state_after_balance_recovers(tmp_path):
    env_file, config, state, credits = write_config(tmp_path, balance=2, state_exists=True)
    opener = FakeOpener([credits])

    assert alert.check_and_alert(env_file, config, state, opener) == "above-threshold"
    assert not state.exists()


def test_does_not_mark_alerted_when_telegram_rejects_notification(tmp_path):
    env_file, config, state, credits = write_config(tmp_path, balance=0.5)
    opener = FakeOpener([credits, {"ok": False}])

    with pytest.raises(alert.AlertCheckError, match="Telegram did not accept"):
        alert.check_and_alert(env_file, config, state, opener)
    assert not state.exists()


def test_refuses_environment_file_with_group_or_world_permissions(tmp_path):
    env_file, config, state, credits = write_config(tmp_path, balance=5)
    if os.name == "nt":
        pytest.skip("Unix file permissions are not available on Windows")
    env_file.chmod(0o640)

    with pytest.raises(alert.AlertCheckError, match="permissions must be 600"):
        alert.check_and_alert(env_file, config, state, FakeOpener([credits]))
