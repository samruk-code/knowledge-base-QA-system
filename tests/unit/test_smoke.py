import kbqa
from kbqa.config import Settings


def test_version() -> None:
    assert kbqa.__version__


def test_settings_from_env(monkeypatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    assert Settings().log_level == "DEBUG"
