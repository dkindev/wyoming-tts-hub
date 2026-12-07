import os
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from pydantic_settings import YamlConfigSettingsSource

from src.config import Settings
from src.tts.models import BackendType


def write_config(tmp_path, body, name="other-config.yml"):
    """Write a config file body and return its path, for a test to point Settings at."""
    config_path = tmp_path / name
    config_path.write_text(body)
    return str(config_path)


class TestTtsStreaming:
    def test_default_is_true(self):
        """streaming defaults to True (enabled)."""
        settings = Settings()
        assert settings.streaming is True

    def test_env_var_disables_streaming(self, monkeypatch):
        """TTS_STREAMING=false sets streaming to False."""
        monkeypatch.setenv("TTS_STREAMING", "false")
        settings = Settings()
        assert settings.streaming is False

    def test_cli_flag_no_streaming_disables(self, monkeypatch):
        """--no-streaming CLI flag sets streaming to False."""
        monkeypatch.setattr("sys.argv", ["prog", "--no-streaming"])
        settings = Settings()
        assert settings.streaming is False

    def test_cli_flag_streaming_enables(self, monkeypatch):
        """--streaming CLI flag sets streaming to True."""
        monkeypatch.setattr("sys.argv", ["prog", "--streaming"])
        settings = Settings()
        assert settings.streaming is True


class TestTtsUri:
    def test_default_uri(self):
        """uri defaults to tcp://127.0.0.1:10200."""
        settings = Settings()
        assert settings.uri == "tcp://127.0.0.1:10200"

    def test_uri_from_env_var(self, monkeypatch):
        """uri is overridable via TTS_URI environment variable."""
        monkeypatch.setenv("TTS_URI", "tcp://0.0.0.0:10201")
        settings = Settings()
        assert settings.uri == "tcp://0.0.0.0:10201"


class TestTtsZeroconf:
    def test_zeroconf_defaults_to_wyoming_tts_hub(self):
        """zeroconf defaults to 'wyoming-tts-hub' (enabled)."""
        settings = Settings()
        assert settings.zeroconf == "wyoming-tts-hub"

    def test_zeroconf_silero_is_truthy(self):
        """Non-empty zeroconf evaluates as truthy (enabled)."""
        settings = Settings()
        assert settings.zeroconf

    def test_zeroconf_from_env_var(self, monkeypatch):
        """zeroconf is overridable via TTS_ZEROCONF environment variable."""
        monkeypatch.setenv("TTS_ZEROCONF", "my_tts")
        settings = Settings()
        assert settings.zeroconf == "my_tts"


class TestSileroSettings:
    def test_silero_settings_defaults(self):
        """SileroSettings has expected defaults."""
        settings = Settings()
        assert settings.silero.sample_rate == 48000
        assert (
            str(settings.silero.models_yml_url)
            == "https://raw.githubusercontent.com/snakers4/silero-models/refs/heads/master/models.yml"
        )
        assert settings.silero.models_yml_hash == ""

    def test_silero_sample_rate_env_var(self, monkeypatch):
        """TTS_SILERO__SAMPLE_RATE overrides sample_rate."""
        monkeypatch.setenv("TTS_SILERO__SAMPLE_RATE", "24000")
        settings = Settings()
        assert settings.silero.sample_rate == 24000

    def test_silero_sample_rate_coerces_from_string(self, monkeypatch):
        """sample_rate is coerced from string to int."""
        monkeypatch.setenv("TTS_SILERO__SAMPLE_RATE", "16000")
        settings = Settings()
        assert settings.silero.sample_rate == 16000

    def test_silero_models_yml_hash_invalid_raises(self, monkeypatch):
        """Invalid models_yml_hash raises ValueError."""
        monkeypatch.setenv("TTS_SILERO__MODELS_YML_HASH", "not-a-valid-hash")
        with pytest.raises(ValueError, match="64-character hex string"):
            Settings()

    def test_silero_models_yml_hash_empty_is_valid(self):
        """Empty models_yml_hash is valid."""
        settings = Settings()
        assert settings.silero.models_yml_hash == ""

    def test_silero_models_yml_hash_none_is_valid(self, monkeypatch):
        """models_yml_hash blanked is treated as empty."""
        monkeypatch.setenv("TTS_SILERO__MODELS_YML_HASH", "   ")
        settings = Settings()
        assert settings.silero.models_yml_hash == ""

    def test_models_dir_env_var(self, monkeypatch):
        """TTS_MODELS_DIR overrides models_dir."""
        monkeypatch.setenv("TTS_MODELS_DIR", "/custom/models")
        settings = Settings()
        assert settings.models_dir == "/custom/models"

    def test_models_dir_comes_from_the_yaml_source(self, monkeypatch, tmp_path):
        """models_dir in the config file wins over the Python default."""
        cfg = write_config(tmp_path, "models_dir: models\n")
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        settings = Settings()

        assert settings.models_dir == "models"

    def test_models_dir_falls_back_to_the_python_default(self):
        """With no config file setting it, models_dir is the Python default.

        Asserted as a literal rather than read from the shipped config.yml, so the
        default cannot be "fixed" by changing the file and left contradicting it.
        """
        settings = Settings()
        assert settings.models_dir == "models"


class TestModelsBlock:
    """Models and Voices are declared in config.yml alone, not through settings sources."""

    MODEL_YAML = """
models:
  silero_ru:
    engine_type: silero
    languages: [ru]
    upstream_id: v5_6_ru
    warmup: true
    voices:
      - name: aidar
        warmup: true
  qwen3_base:
    engine_type: qwen3
    languages: [ru]
    enabled: false
    voices:
      - name: bandit
        ref_audio: data/voice_profiles/bandit.mp3
"""

    def test_an_absent_block_is_empty(self, monkeypatch, tmp_path):
        """A config with no models serves none; the block is optional."""
        cfg = write_config(tmp_path, "models_dir: models\n")
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        assert Settings().models == {}

    def test_the_block_is_read_from_the_config_file(self, monkeypatch, tmp_path):
        """Model Info fields and Voice fields come from the one YAML document."""
        cfg = write_config(tmp_path, self.MODEL_YAML)
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        settings = Settings()

        assert list(settings.models) == ["silero_ru", "qwen3_base"]
        ru = settings.models["silero_ru"]
        assert ru.engine_type.value == "silero"
        assert ru.languages == ["ru"]
        assert ru.upstream_id == "v5_6_ru"
        assert ru.enabled is True
        assert ru.warmup is True
        assert ru.voices[0].name == "aidar"
        assert ru.voices[0].warmup is True
        assert settings.models["qwen3_base"].enabled is False

    def test_an_absent_backend_type_means_torch(self, monkeypatch, tmp_path):
        """An entry with no `backend_type` still runs on torch, as shipped models do."""
        cfg = write_config(
            tmp_path,
            "models:\n  plain:\n    engine_type: silero\n    languages: [ru]\n",
        )
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        model = Settings().models["plain"]

        assert model.backend_type is BackendType.TORCH

    def test_an_empty_backend_type_means_torch(self, monkeypatch, tmp_path):
        """Writing `backend_type:` with no value is the same as leaving it out."""
        cfg = write_config(
            tmp_path,
            "models:\n  plain:\n    engine_type: silero\n    languages: [ru]\n    backend_type:\n",
        )
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        assert Settings().models["plain"].backend_type is BackendType.TORCH

    def test_a_declared_backend_type_is_read(self, monkeypatch, tmp_path):
        """A model declares the backend that will execute it in its own entry."""
        cfg = write_config(
            tmp_path,
            "models:\n  plain:\n    engine_type: silero\n    languages: [ru]\n"
            "    backend_type: openai\n",
        )
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        model = Settings().models["plain"]

        assert model.backend_type is BackendType.OPENAI

    def test_flags_have_their_documented_defaults(self, monkeypatch, tmp_path):
        """An omitted enabled or warmup is true or false respectively, for Models and Voices."""
        cfg = write_config(
            tmp_path,
            "models:\n  plain:\n    engine_type: silero\n    languages: [ru]\n"
            "    voices:\n      - name: aidar\n",
        )
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        settings = Settings()
        model = settings.models["plain"]

        assert model.enabled is True
        assert model.warmup is False
        assert model.voices[0].warmup is False

    def test_the_block_generates_no_cli_flag(self, monkeypatch, tmp_path):
        """A `--models` flag cannot override the block the server reads."""
        cfg = write_config(tmp_path, self.MODEL_YAML)
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg, "--models", "not-a-mapping"])

        settings = Settings()
        assert list(settings.models) == ["silero_ru", "qwen3_base"]

    def test_models_dir_still_has_its_cli_flag(self, monkeypatch):
        """Skipping the `models` block must not swallow the sibling `models_dir` flag."""
        monkeypatch.setattr("sys.argv", ["prog", "--models_dir", "/from/cli"])

        settings = Settings()
        assert settings.models_dir == "/from/cli"

    @pytest.mark.parametrize(
        "flag",
        [
            "--active_models",
            "--warmup_models",
            "--warmup_voices",
            "--data_yml_path",
        ],
    )
    def test_the_retired_settings_have_no_cli_flag(self, monkeypatch, flag):
        """A flag from the removed id lists or retired data-file path names no setting."""
        monkeypatch.setattr("sys.argv", ["prog", flag, "a"])

        settings = Settings()
        assert not hasattr(settings, flag.removeprefix("--"))
        assert flag.removeprefix("--") not in Settings.model_fields

    def test_the_shipped_config_declares_the_served_models(self):
        """The config.yml that ships is itself the model/Voice source of truth."""
        config = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yml").read_text())

        assert set(config["models"]) == {
            "silero_ru",
            "silero_en",
            "qwen3_base",
            "qwen3_custom_voice",
            "openai_tts_hd",
        }
        assert config["models"]["silero_ru"]["warmup"] is True
        assert config["models"]["qwen3_base"]["enabled"] is False
        assert config["models"]["qwen3_custom_voice"]["enabled"] is False
        assert config["models"]["openai_tts_hd"]["enabled"] is False
        assert "active_models" not in config
        assert "warmup_models" not in config
        assert "warmup_voices" not in config
        assert "data_yml_path" not in config


class TestMaxVoicePrompts:
    def test_default_matches_the_hard_coded_prompt_cache_capacity(self):
        """max_voice_prompts defaults to the capacity the engines hard-code today.

        Asserted as a literal rather than read from an engine, so the default cannot
        be "fixed" alongside the hard-coded value and left contradicting them both.
        """
        settings = Settings()
        assert settings.max_voice_prompts == 8

    def test_rejects_values_below_one_like_the_model_cache_cap(self, monkeypatch):
        """A non-positive cap is a validation error, not a silently broken cache."""
        monkeypatch.setenv("TTS_MAX_VOICE_PROMPTS", "0")
        with pytest.raises(ValueError, match="greater than or equal to 1"):
            Settings()

    def test_env_var_populates(self, monkeypatch):
        """TTS_MAX_VOICE_PROMPTS overrides the prompt-cache cap."""
        monkeypatch.setenv("TTS_MAX_VOICE_PROMPTS", "12")
        settings = Settings()
        assert settings.max_voice_prompts == 12

    def test_yaml_populates(self, monkeypatch, tmp_path):
        """max_voice_prompts in the config file overrides the Python default."""
        cfg = write_config(tmp_path, "max_voice_prompts: 3\n")
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        settings = Settings()
        assert settings.max_voice_prompts == 3

    def test_cli_flag_populates(self, monkeypatch):
        """--max_voice_prompts CLI flag populates the setting."""
        monkeypatch.setattr("sys.argv", ["prog", "--max_voice_prompts", "10"])

        settings = Settings()
        assert settings.max_voice_prompts == 10


class TestServerWideBackendIsGone:
    """A backend is chosen per Model Info, so Settings has no backend of its own."""

    def test_settings_does_not_expose_a_backend_type(self):
        """Neither the field nor an attribute survives on Settings."""
        assert "backend_type" not in Settings.model_fields
        assert not hasattr(Settings(), "backend_type")

    def test_the_cli_flag_names_nothing(self, monkeypatch):
        """A retired --backend_type flag cannot configure the server."""
        monkeypatch.setattr("sys.argv", ["prog", "--backend_type", "openai"])

        settings = Settings()

        assert not hasattr(settings, "backend_type")

    def test_the_environment_variable_names_nothing(self, monkeypatch):
        """TTS_BACKEND_TYPE is ignored rather than selecting a backend."""
        monkeypatch.setenv("TTS_BACKEND_TYPE", "openai")

        settings = Settings()

        assert not hasattr(settings, "backend_type")

    def test_the_shipped_config_has_no_top_level_backend(self):
        """config.yml declares a backend only on the model that needs one."""
        config = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yml").read_text())

        assert "backend_type" not in config
        assert {
            model_id for model_id, model in config["models"].items() if "backend_type" in model
        } == {"openai_tts_hd"}


class TestTorchSettings:
    def test_device_defaults_to_cpu(self):
        """device defaults to 'cpu' when no source sets it."""
        settings = Settings()
        assert settings.torch.device == "cpu"

    def test_device_from_env_var(self, monkeypatch):
        """TTS_TORCH__DEVICE overrides the compute device."""
        monkeypatch.setenv("TTS_TORCH__DEVICE", "cuda")
        settings = Settings()
        assert settings.torch.device == "cuda"

    def test_device_from_the_config_file(self, monkeypatch, tmp_path):
        """device in the config file overrides the Python default."""
        cfg = write_config(tmp_path, "torch:\n  device: cuda\n")
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        settings = Settings()

        assert settings.torch.device == "cuda"


class TestYamlConfigSource:
    def test_config_yml_overrides_defaults(self, monkeypatch, tmp_path):
        """Values in the config file take priority over the Field defaults."""
        cfg = write_config(
            tmp_path,
            ""
            "env_type: production\n"
            "uri: tcp://0.0.0.0:10201\n"
            "max_models: 5\n"
            "torch:\n  num_threads: 8\n"
            "silero:\n  sample_rate: 24000\n",
        )
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        settings = Settings()

        assert settings.env_type == "production"
        assert settings.uri == "tcp://0.0.0.0:10201"
        assert settings.torch.num_threads == 8
        assert settings.silero.sample_rate == 24000
        assert settings.max_models == 5

    def test_yaml_source_is_in_priority_chain(self):
        """YamlConfigSettingsSource is present in the priority chain."""
        sources = Settings.settings_customise_sources(Settings, None, None, None, None)
        assert any(
            issubclass(s, YamlConfigSettingsSource)
            if isinstance(s, type)
            else isinstance(s, YamlConfigSettingsSource)
            for s in sources
        )


class TestHermeticConstruction:
    """Settings see only what the test set up, whatever the machine has configured."""

    def test_checked_in_config_file_is_not_read(self):
        """The repository's config.yml does not reach a test.

        That file sets env_type to production; a test that reads only its own
        sources gets the Field default instead.
        """
        settings = Settings()

        assert settings.env_type == "development"

    def test_local_env_file_is_not_read(self):
        """A .env file beside the test does not reach it."""
        local_env = Path(".env")
        local_env.write_text("TTS_MODELS_DIR=/from/local/env\n")

        settings = Settings()

        assert settings.models_dir == "models"
        assert settings.models == {}

    def test_the_shipped_config_agrees_with_the_default(self):
        """The file and the default name one directory, so neither can drift alone.

        The documented Docker run command mounts this directory, so an operator who
        deletes the line from their own configuration lands on the layout the docs
        describe rather than a second, undocumented one.
        """
        shipped = yaml.safe_load(
            (Path(__file__).resolve().parent.parent / "config.yml").read_text()
        )

        assert shipped["models_dir"] == Settings.model_fields["models_dir"].default

    def test_config_path_environment_variable_selects_the_config_file(self, monkeypatch, tmp_path):
        """TTS_CONFIG_PATH decides which YAML file the source reads."""
        cfg = write_config(
            tmp_path,
            "models_dir: /from/config/path\n",
            name="elsewhere.yml",
        )
        monkeypatch.setenv("TTS_CONFIG_PATH", cfg)

        settings = Settings()

        assert settings.models_dir == "/from/config/path"
        assert settings.models == {}

    def test_a_test_can_still_override_through_the_environment(self, monkeypatch):
        """The environment remains a way to set a setting when a test means to."""
        monkeypatch.setenv("TTS_MODELS_DIR", "/set/by/test")

        settings = Settings()

        assert settings.models_dir == "/set/by/test"

    def test_standard_openai_environment_does_not_leak(self):
        """The unprefixed OpenAI variables Settings falls back to are cleared too."""
        assert os.environ.get("OPENAI_API_KEY") is None
        assert Settings().normalization.openai.api_key == ""


class TestShippedNormalizationPrompts:
    """The prompts the project ships live in one registry and are named by id."""

    @staticmethod
    def shipped():
        """The shipped config.yml, which holds models and prompts alike."""
        root = Path(__file__).resolve().parent.parent
        config = yaml.safe_load((root / "config.yml").read_text())
        return config, config

    @staticmethod
    def prompt_ids(config, text_format) -> dict[str, str]:
        """Every Language a server-wide prompt is written for, mapped to its prompt id."""
        return config["normalization"][text_format].get("prompts") or {}

    @staticmethod
    def prompt_keys(config) -> set[str]:
        """Every Language a server-wide prompt is keyed by, across both Text Formats."""
        return {
            language
            for text_format in ("text", "ssml")
            for language in TestShippedNormalizationPrompts.prompt_ids(config, text_format)
        }

    def test_the_shipped_file_prompts_something(self):
        """Guard against the checks below passing because no prompt is written."""
        config, _ = self.shipped()

        assert self.prompt_keys(config)

    def test_the_shipped_file_carries_a_prompt_registry(self):
        """The registry is a top-level mapping keyed by prompt id, not a list.

        Every entry carries the instruction text and the LLM model to normalize
        with, because those two are what a normalizer is built from.
        """
        config, _ = self.shipped()

        registry = config.get("prompts")
        assert isinstance(registry, dict), "config.yml carries no top-level 'prompts' registry"
        assert registry, "the shipped prompt registry is empty"
        for prompt_id, prompt in registry.items():
            assert prompt["text"], f"prompt '{prompt_id}' has no instruction text"
            assert prompt["model"], f"prompt '{prompt_id}' names no LLM model"

    def test_normalization_settings_reference_the_registry_by_id(self):
        """A normalization setting holds a prompt id, never inline text or a model.

        An inline entry is how the two prompt mechanisms stayed separate, so it is
        refused by the schema and asserted absent in the shipped file alike.
        """
        config, _ = self.shipped()
        registry = config["prompts"]

        for text_format in ("text", "ssml"):
            for language, prompt_id in self.prompt_ids(config, text_format).items():
                assert isinstance(
                    prompt_id, str
                ), f"{language}/{text_format} inlines a prompt; write its id instead"
                assert (
                    prompt_id in registry
                ), f"{language}/{text_format} references undeclared prompt id '{prompt_id}'"

    def test_every_prompt_is_keyed_by_a_declared_language(self):
        """A prompt keyed by a locale is unreachable and fails silently.

        The Language a request resolves to is one a Model Info declares, and a locale
        form is refused as a request Language, so a prompt stored under one can never
        be selected.
        """
        config, data = self.shipped()
        declared = {
            language for model in data["models"].values() for language in model["languages"]
        }

        unreachable = self.prompt_keys(config) - declared

        assert not unreachable, f"keyed by a Language no Model Info declares: {sorted(unreachable)}"


class TestPromptRegistry:
    """The registry and the id references are read from the config file."""

    def test_the_registry_is_read_from_the_config_file(self, monkeypatch, tmp_path):
        cfg = write_config(
            tmp_path,
            "prompts:\n"
            "  ru_text:\n"
            "    text: 'normalize russian'\n"
            "    model: qwen3.5:4b\n"
            "normalization:\n"
            "  text:\n"
            "    prompts:\n"
            "      ru: ru_text\n",
        )
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        settings = Settings()

        assert settings.prompts["ru_text"].text == "normalize russian"
        assert settings.prompts["ru_text"].model == "qwen3.5:4b"
        assert settings.normalization.text.prompts == {"ru": "ru_text"}

    def test_a_prompt_entry_missing_its_model_is_refused(self, monkeypatch, tmp_path):
        """A registry entry names the LLM model to normalize with; one without it is half an entry."""
        cfg = write_config(tmp_path, "prompts:\n  ru_text:\n    text: 'normalize'\n")
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        with pytest.raises(ValidationError, match="model"):
            Settings()

    def test_inline_prompt_text_and_model_are_refused(self, monkeypatch, tmp_path):
        """The old inline shape fails validation rather than loading as a second registry."""
        cfg = write_config(
            tmp_path,
            "normalization:\n"
            "  text:\n"
            "    prompts:\n"
            "      ru:\n"
            "        text: 'normalize russian'\n"
            "        model: qwen3.5:4b\n",
        )
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg])

        with pytest.raises(ValidationError, match="prompts"):
            Settings()

    def test_the_registry_generates_no_cli_flag(self, monkeypatch, tmp_path):
        """The prompt block belongs to the config file, so the CLI parser has no flag for it.

        A flag generated from the schema would read `--prompts` as a string and fail
        validation, which is how a config-file-only block turns into an operator
        typing a flag that cannot work.
        """
        cfg = write_config(tmp_path, "prompts:\n  ru_text:\n    text: t\n    model: m\n")
        monkeypatch.setattr("sys.argv", ["prog", "--config", cfg, "--prompts", "ru:ru_text"])

        settings = Settings()

        assert list(settings.prompts) == ["ru_text"]


def test_env_example_carries_no_prompt_keys():
    """Server-wide prompts live only in the config file, so the template omits them.

    The two files are both read at runtime and are held to each other by
    `test_env_example.py`; a prompt key added to the template would claim an
    environment variable that nothing reads.

    The spellings are checked directly rather than the word PROMPTS: the
    Voice Prompt cache cap legitimately spells `MAX_VOICE_PROMPTS`.
    """
    template = (Path(__file__).resolve().parent.parent / ".env.example").read_text().upper()

    assert "TTS_NORMALIZATION__TEXT__PROMPTS" not in template
    assert "TTS_NORMALIZATION__SSML__PROMPTS" not in template


class TestRequiresBackend:
    """`Settings.requires_backend` answers from Enabled Model Configs only, any Backend."""

    @staticmethod
    def settings_with_backend(declared_backend: BackendType, enabled: bool) -> Settings:
        """One Model Info declaring `declared_backend`, enabled or not."""
        return Settings(
            models={
                "model": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "backend_type": declared_backend.value,
                    "enabled": enabled,
                }
            },
            _env_file=None,
        )

    @pytest.mark.parametrize("queried_backend", list(BackendType))
    def test_an_instance_with_no_models_requires_nothing(self, queried_backend):
        settings = Settings(models={}, _env_file=None)

        assert settings.requires_backend(queried_backend) is False

    @pytest.mark.parametrize(
        ("declared_backend", "enabled", "queried_backend", "expected"),
        [
            (BackendType.TORCH, True, BackendType.TORCH, True),
            (BackendType.TORCH, True, BackendType.OPENAI, False),
            (BackendType.TORCH, False, BackendType.TORCH, False),
            (BackendType.TORCH, False, BackendType.OPENAI, False),
            (BackendType.OPENAI, True, BackendType.TORCH, False),
            (BackendType.OPENAI, True, BackendType.OPENAI, True),
            (BackendType.OPENAI, False, BackendType.TORCH, False),
            (BackendType.OPENAI, False, BackendType.OPENAI, False),
        ],
    )
    def test_truth_table(self, declared_backend, enabled, queried_backend, expected):
        """Only an Enabled Model Info declaring this backend makes it required."""
        settings = self.settings_with_backend(declared_backend, enabled)

        assert settings.requires_backend(queried_backend) is expected

    def test_answers_from_enabled_models_only_when_backends_are_mixed(self):
        """A disabled Model Info's backend cannot tip the answer."""
        settings = Settings(
            models={
                "local": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "backend_type": "torch",
                    "enabled": True,
                },
                "delegated": {
                    "engine_type": "proxy",
                    "languages": ["en"],
                    "backend_type": "openai",
                    "enabled": False,
                },
            },
            _env_file=None,
        )

        assert settings.requires_backend(BackendType.TORCH) is True
        assert settings.requires_backend(BackendType.OPENAI) is False
