"""Models and Voices are declared in config.yml and served from the settings.

Config-to-storage-to-Describe integration: `Settings` reads the YAML file, the
**PredefinedConfigDataBuilder** assembles the Predefined Data, `InMemoryDataStorage`
indexes it, and a Wyoming Describe shows what a client would receive. An Engine
Manager stands in for startup warming; invalid entries are refused at the
`Settings` boundary; shipped configuration is checked against what boots.

Assembly itself is tested in `tests/test_predefined_data_builder.py`.
"""

from pathlib import Path

import pytest
import yaml
from wyoming.info import Describe, Info

from src.config import Settings
from src.handler import TtsEngineHubEventHandler
from src.predefined_data import PredefinedConfigDataBuilder
from src.tts.data_storage import InMemoryDataStorage
from src.tts.engine_hub import TtsEngineHub
from src.tts.engine_manager import TtsEngineManager
from src.tts.models import BackendType, TextFormat
from tests.helpers import (
    FakeEngineFactory,
    FakeTtsEngine,
    WyomingClient,
    storage_for_models,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def settings_from_config(tmp_path: Path, body: str, monkeypatch) -> Settings:
    """Read a config.yml holding exactly this body, with no other source winning."""
    path = tmp_path / "config.yml"
    path.write_text(body)
    monkeypatch.setenv("TTS_CONFIG_PATH", str(path))
    return Settings()


def storage_from_settings(settings: Settings) -> InMemoryDataStorage:
    return InMemoryDataStorage(PredefinedConfigDataBuilder(settings).build())


def shipped_storage() -> InMemoryDataStorage:
    config = yaml.safe_load((REPO_ROOT / "config.yml").read_text())
    return storage_for_models(config["models"])


MINIMAL_MODEL = """
models:
  plain:
    engine_type: silero
    languages: [ru]
    voices:
      - name: aidar
"""


class TestParsingTheModelsBlock:
    def test_a_model_that_says_nothing_extra_is_enabled_and_cold(self, tmp_path, monkeypatch):
        """Absent flags take their defaults: served, but not warmed at startup."""
        storage = storage_from_settings(settings_from_config(tmp_path, MINIMAL_MODEL, monkeypatch))

        model_info = storage.get_model_info("plain")
        assert model_info is not None
        assert model_info.warmup is False
        voice = storage.get_voice("plain-aidar")
        assert voice is not None
        assert voice.name == "aidar"
        assert voice.speaker == "aidar"
        assert voice.warmup is False

    def test_the_declared_backend_reaches_the_model_info(self, tmp_path, monkeypatch):
        """The backend a model declares travels with it into the domain data."""
        storage = storage_from_settings(
            settings_from_config(
                tmp_path,
                """
models:
  plain:
    engine_type: silero
    languages: [ru]
    backend_type: openai
""",
                monkeypatch,
            )
        )

        assert storage.get_model_info("plain").backend_type is BackendType.OPENAI

    def test_a_model_with_no_declared_backend_carries_torch(self, tmp_path, monkeypatch):
        """The domain Model Info defaults to torch without needing a config entry."""
        storage = storage_from_settings(settings_from_config(tmp_path, MINIMAL_MODEL, monkeypatch))

        assert storage.get_model_info("plain").backend_type is BackendType.TORCH


class TestEnabledAndWarmupFlags:
    async def test_a_disabled_models_languages_are_not_advertised(self, tmp_path, monkeypatch):
        """The Wyoming Info is built only from served Voices and their Model Infos."""
        body = """
models:
  served:
    engine_type: silero
    languages: [ru]
    voices:
      - name: aidar
  hidden:
    engine_type: silero
    languages: [de]
    enabled: false
    voices:
      - name: ghost
"""
        storage = storage_from_settings(settings_from_config(tmp_path, body, monkeypatch))
        client = WyomingClient()
        handler = TtsEngineHubEventHandler(
            engine=None,
            data_storage=storage,
            wyoming_service_name="test",
            supports_synthesize_streaming=True,
            throw_detailed_errors=True,
            reader=client.reader,
            writer=client.writer,
        )

        events = await client.send(handler, Describe().event())

        voices = Info.from_event(events[0]).tts[0].voices
        assert [voice.name for voice in voices] == ["served-aidar"]
        assert [language for voice in voices for language in voice.languages] == ["ru"]

    async def test_a_request_for_a_disabled_voice_is_refused_as_unknown(
        self, tmp_path, monkeypatch
    ):
        """A disabled model's Voice cannot be synthesized by naming its id."""
        body = """
models:
  hidden:
    engine_type: silero
    languages: [de]
    enabled: false
    voices:
      - name: ghost
"""
        storage = storage_from_settings(settings_from_config(tmp_path, body, monkeypatch))
        hub = TtsEngineHub(
            max_concurrent_sentences_per_model=1,
            middlewares=[],
            engine_manager=None,
            data_storage=storage,
        )

        with pytest.raises(ValueError, match="Unsupported voice: hidden-ghost"):
            [
                chunk
                async for chunk in hub.synthesize_pcm_chunks(
                    "hello", "hidden-ghost", TextFormat.TEXT
                )
            ]

    async def test_the_engine_manager_warms_only_flagged_models_and_voices(
        self, tmp_path, monkeypatch
    ):
        """A config-derived storage drives startup warming through the flags."""
        body = """
models:
  eager:
    engine_type: silero
    languages: [ru]
    warmup: true
    voices:
      - name: aidar
        ref_audio: data/voice_profiles/aidar.mp3
        warmup: true
      - name: baya
  lazy:
    engine_type: silero
    languages: [en]
    voices:
      - name: henry
"""
        storage = storage_from_settings(settings_from_config(tmp_path, body, monkeypatch))
        eager_engine = FakeTtsEngine(storage.get_model_info("eager"))
        lazy_engine = FakeTtsEngine(storage.get_model_info("lazy"))
        factory = FakeEngineFactory(engines={"eager": eager_engine, "lazy": lazy_engine})
        manager = TtsEngineManager(
            cache_half_life_seconds=60,
            cache_capacity=2,
            inference_timeout=5,
            max_concurrent_sentences_per_model=1,
            max_voice_prompts=8,
            engine_factory=factory,
            data_storage=storage,
        )

        await manager.warmup()
        await manager.close()

        assert eager_engine.warmup_count == 1
        assert lazy_engine.warmup_count == 0
        assert [voice.id for voice in eager_engine.warmup_voices[0]] == ["eager-aidar"]


class TestInvalidEntries:
    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (
                """
models:
  broken:
    languages: [ru]
""",
                ["broken", "engine_type"],
            ),
            (
                """
models:
  broken:
    engine_type: unknown
    languages: [ru]
""",
                ["broken", "engine_type", "unknown"],
            ),
            (
                """
models:
  broken:
    engine_type: silero
    languages: [ru]
    backend_type: bogus
""",
                ["broken", "backend_type", "bogus"],
            ),
            (
                """
models:
  broken:
    engine_type: silero
    languages: []
""",
                ["broken", "languages"],
            ),
            (
                """
models:
  broken:
    engine_type: silero
    languages: [ru]
    voices:
      - name: "   "
""",
                ["broken", "name"],
            ),
            (
                """
models:
  broken:
    engine_type: silero
    languages: [ru]
    voices:
      - name: aidar
      - name: aidar
""",
                ["broken", "aidar", "duplicate"],
            ),
        ],
    )
    def test_a_bad_entry_fails_naming_the_model_and_the_field(
        self, tmp_path, monkeypatch, body, expected
    ):
        """Startup errors point at the entry an operator has to fix."""
        with pytest.raises(ValueError) as exc_info:
            settings_from_config(tmp_path, body, monkeypatch)

        message = str(exc_info.value)
        for fragment in expected:
            assert fragment in message, f"{fragment!r} missing from: {message}"

    def test_an_undeclared_prompt_id_fails_naming_the_voice_and_field(self, tmp_path, monkeypatch):
        """The prompt registry is the one source of truth for both reference homes."""
        from src.main import validate_prompt_references

        body = (
            MINIMAL_MODEL
            + """        normalization:
          ru:
            text:
              type: openai
              prompt_id: ghost
"""
        )
        settings = settings_from_config(tmp_path, body, monkeypatch)

        with pytest.raises(ValueError) as exc_info:
            validate_prompt_references(settings, storage_from_settings(settings))

        message = str(exc_info.value)
        assert "plain-aidar" in message
        assert "prompt_id" in message
        assert "ghost" in message


class TestShippedConfiguration:
    def test_the_shipped_file_serves_silero_ru_and_silero_en(self):
        """A fresh boot has exactly the two Silero Models, with RU warmed."""
        storage = shipped_storage()

        assert {model.id: model.warmup for model in storage.get_model_infos()} == {
            "silero_ru": True,
            "silero_en": False,
        }

    def test_the_shipped_qwen_models_are_disabled_and_download_nothing(self):
        """Qwen examples stay declared but cold until an operator enables them."""
        config = yaml.safe_load((REPO_ROOT / "config.yml").read_text())
        storage = shipped_storage()

        for model_id in ("qwen3_base", "qwen3_custom_voice"):
            assert config["models"][model_id]["enabled"] is False
            assert storage.get_model_info(model_id) is None
        assert storage.get_voice("qwen3_base-bandit") is None
