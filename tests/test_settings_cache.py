"""The autouse hermetic fixture must not let one test's Settings reach the next."""

from src.config import get_settings

STALE_APP_NAME = "settings-from-a-previous-test"


def test_a_test_can_cache_settings(monkeypatch):
    """Prime the cache the way a test that calls the public getter does."""
    monkeypatch.setenv("TTS_APP_NAME", STALE_APP_NAME)

    assert get_settings().app_name == STALE_APP_NAME


def test_the_next_test_does_not_inherit_them():
    """A cached Settings from an earlier test is not this test's configuration."""
    assert get_settings().app_name == "Wyoming TTS Hub"
