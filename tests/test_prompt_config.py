"""The `prompts` registry in config.yml becomes domain Prompts for the storage."""

from src.config import Settings
from src.predefined_data import PredefinedConfigDataBuilder
from src.tts.data_storage import InMemoryDataStorage


def storage_from_settings(settings: Settings) -> InMemoryDataStorage:
    """Build the storage the server builds from the same settings."""
    return InMemoryDataStorage(PredefinedConfigDataBuilder(settings).build())


class TestTranslatingThePromptsRegistry:
    def test_each_registry_entry_becomes_a_prompt_carrying_its_fields(self, tmp_path, monkeypatch):
        """The registry key is the Prompt id; text and model come from its entry."""
        config_path = tmp_path / "config.yml"
        config_path.write_text(
            "prompts:\n"
            "  ru_text:\n"
            '    text: "Normalize digits"\n'
            '    model: "qwen3.5:4b"\n'
            "  en_text:\n"
            '    text: "Expand abbreviations"\n'
            '    model: "gpt-4o"\n'
        )
        monkeypatch.setenv("TTS_CONFIG_PATH", str(config_path))

        storage = storage_from_settings(Settings())

        assert {prompt.id: (prompt.text, prompt.model) for prompt in storage.get_prompts()} == {
            "ru_text": ("Normalize digits", "qwen3.5:4b"),
            "en_text": ("Expand abbreviations", "gpt-4o"),
        }

    def test_an_absent_registry_yields_no_prompts(self):
        """A config with no `prompts` block still builds storage cleanly."""
        storage = storage_from_settings(Settings(_env_file=None))

        assert storage.get_prompts() == ()
