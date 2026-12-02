import pytest


@pytest.fixture(autouse=True)
def _own_codex_homes(tmp_path, monkeypatch):
    """Tests never touch the real Codex homes: the agent's own home and the login both point into tmp_path."""
    monkeypatch.setenv("PRUNEAGENT_CODEX_HOME", str(tmp_path / "codex-agent-home"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-login-home"))


@pytest.fixture(autouse=True)
def _own_database(tmp_path, monkeypatch):
    """Quick tests, damage tables and device profiles are read from the test's own database (inputs.py)."""
    from pruneagent import inputs

    monkeypatch.setattr(inputs, "DEFAULT_ROOT", tmp_path / "runs")
