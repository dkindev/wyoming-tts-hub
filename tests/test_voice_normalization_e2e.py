import yaml

from src.config import (
    NormalizationSettings,
    PromptConfig,
    TextFormatNormalizationSettings,
)
from src.tts.models import TextFormat
from src.tts.preprocessing import (
    OpenAiTextNormalizer,
    PlainTextNormalizer,
    TextNormalizerFactory,
)
from tests.helpers import make_voice, storage_for_models

# The prompt registry the Voice's prompt_id resolves against, as config.yml holds it.
REGISTRY = {"ru_text": PromptConfig(text="Normalize Russian text", model="qwen3.5:4b")}

YAML_WITH_LLM_NORMALIZATION = """
models:
  v5_6_ru:
    engine_type: silero
    languages: [ru]
    voices:
      - name: aidar
        normalization:
          ru:
            text:
              enabled: true
              type: openai
              prompt_id: ru_text
"""

YAML_WITH_DISABLED_NORMALIZATION = """
models:
  v5_6_ru:
    engine_type: silero
    languages: [ru]
    voices:
      - name: aidar
        normalization:
          ru:
            text:
              enabled: false
              type: openai
              prompt_id: ru_text
"""

YAML_WITHOUT_NORMALIZATION = """
models:
  v5_6_ru:
    engine_type: silero
    languages: [ru]
    voices:
      - name: aidar
"""


class TestE2EVoiceNormalizationLLM:
    """End-to-end: config.yml normalization -> factory returns OpenAiTextNormalizer."""

    def test_llm_voice_normalization_returns_openai_normalizer(self, tmp_path, mock_openai_client):
        config_yml = tmp_path / "config.yml"
        config_yml.write_text(YAML_WITH_LLM_NORMALIZATION)

        models = yaml.safe_load(config_yml.read_text())["models"]
        storage = storage_for_models(models)
        factory = TextNormalizerFactory(
            openai_client=mock_openai_client,
            settings=NormalizationSettings(),
            storage=storage,
            prompts=REGISTRY,
        )

        voice = make_voice(
            voice_id="v5_6_ru-aidar",
            name="aidar",
        )
        result = factory.create(voice=voice, text_format=TextFormat.TEXT, language="ru")

        assert isinstance(result, OpenAiTextNormalizer)
        assert result._model == "qwen3.5:4b"


class TestE2EVoiceNormalizationDisabled:
    """End-to-end: normalization enabled:false -> factory returns None."""

    def test_disabled_normalization_returns_none(self, tmp_path, mock_openai_client):
        config_yml = tmp_path / "config.yml"
        config_yml.write_text(YAML_WITH_DISABLED_NORMALIZATION)

        models = yaml.safe_load(config_yml.read_text())["models"]
        storage = storage_for_models(models)
        factory = TextNormalizerFactory(
            openai_client=mock_openai_client,
            settings=NormalizationSettings(),
            storage=storage,
            prompts=REGISTRY,
        )

        voice = make_voice(
            voice_id="v5_6_ru-aidar",
            name="aidar",
        )
        result = factory.create(voice=voice, text_format=TextFormat.TEXT, language="ru")

        assert result is None


class TestE2ENoVoiceNormalizationFallsThrough:
    """End-to-end: Voice without normalization -> falls back to system defaults."""

    def test_no_normalization_uses_system_default(self, tmp_path, mock_openai_client):
        config_yml = tmp_path / "config.yml"
        config_yml.write_text(YAML_WITHOUT_NORMALIZATION)

        models = yaml.safe_load(config_yml.read_text())["models"]
        storage = storage_for_models(models)
        settings = NormalizationSettings(
            text=TextFormatNormalizationSettings(enabled=True),
        )
        factory = TextNormalizerFactory(
            openai_client=mock_openai_client,
            settings=settings,
            storage=storage,
            prompts=REGISTRY,
        )

        voice = make_voice(
            voice_id="v5_6_ru-aidar",
            name="aidar",
        )
        result = factory.create(voice=voice, text_format=TextFormat.TEXT, language="ru")

        assert isinstance(result, PlainTextNormalizer)
