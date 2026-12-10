"""The builder is the one way startup obtains the Predefined Data it serves."""

from src.config import Settings
from src.predefined_data import PredefinedConfigDataBuilder


def make_settings(**overrides) -> Settings:
    """Settings declaring one enabled Model Info with a Voice and a Prompt."""
    return Settings(
        models={
            "plain": {
                "engine_type": "silero",
                "languages": ["ru"],
                "voices": [{"name": "aidar"}],
            }
        },
        prompts={"ru_text": {"text": "Normalize digits", "model": "qwen3.5:4b"}},
        _env_file=None,
        **overrides,
    )


class TestBuild:
    def test_the_catalogue_is_assembled_from_the_settings_it_was_given(self):
        """Model Infos, Voices and Prompts in the served catalogue come from Settings."""
        data = PredefinedConfigDataBuilder(make_settings()).build()

        assert [model.id for model in data.models] == ["plain"]
        assert [voice.id for voice in data.voices] == ["plain-aidar"]
        assert [(prompt.id, prompt.text) for prompt in data.prompts] == [
            ("ru_text", "Normalize digits")
        ]
