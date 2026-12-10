"""The builder is the one way startup obtains the Predefined Data it serves.

Assembly tests live here: which Model Infos are served, how Voices,
VoiceNormalizations and Prompts are built, disabled entries dropped, Upstream Id
fallback, tuple collections, and the disabled-model warm-up warning.
"""

import unittest.mock
from typing import Any

import pytest

from src.config import Settings
from src.predefined_data import PredefinedConfigDataBuilder
from src.tts.models import NormalizationType, ProxyConfig, TextFormat


def make_settings(**overrides) -> Settings:
    """Settings declaring one enabled Model Info with a Voice; overrides replace defaults."""
    values: dict[str, Any] = {
        "models": {
            "plain": {
                "engine_type": "silero",
                "languages": ["ru"],
                "voices": [{"name": "aidar"}],
            }
        },
        "_env_file": None,
    }
    values.update(overrides)
    return Settings(**values)


def build(settings: Settings):
    return PredefinedConfigDataBuilder(settings).build()


class TestBuild:
    def test_the_catalogue_is_assembled_from_the_settings_it_was_given(self):
        """Model Infos, Voices and Prompts in the served catalogue come from Settings."""
        data = build(
            make_settings(prompts={"ru_text": {"text": "Normalize digits", "model": "qwen3.5:4b"}})
        )

        assert [model.id for model in data.models] == ["plain"]
        assert [voice.id for voice in data.voices] == ["plain-aidar"]
        assert [(prompt.id, prompt.text) for prompt in data.prompts] == [
            ("ru_text", "Normalize digits")
        ]


class TestModelInfos:
    def test_declared_languages_reach_the_model_info_as_a_tuple(self):
        """Config declares a list, but the served Model Info holds an immutable tuple."""
        data = build(
            make_settings(
                models={
                    "multi": {
                        "engine_type": "silero",
                        "languages": ["ru", "en"],
                        "voices": [{"name": "aidar"}],
                    }
                }
            )
        )

        model_info = data.models[0]
        assert model_info.languages == ("ru", "en")
        assert isinstance(model_info.languages, tuple)

    def test_enabled_model_infos_reach_the_data_exactly_as_declared(self, monkeypatch):
        """Every field an Enabled Model Info declares travels into the Model Info."""
        monkeypatch.setenv("EXAMPLE_KEY", "sk-provider-key")
        data = build(
            make_settings(
                models={
                    "full": {
                        "engine_type": "proxy",
                        "backend_type": "openai",
                        "languages": ["en"],
                        "ssml_supported": True,
                        "language_auto_detected": True,
                        "hash_prefix": "hash",
                        "revision": "rev",
                        "upstream_id": "  upstream  ",
                        "warmup": True,
                        "proxy_config": {
                            "base_url": "https://api.example.com/v1",
                            "api_key_env": "EXAMPLE_KEY",
                        },
                    }
                }
            )
        )

        (model_info,) = data.models
        assert model_info.id == "full"
        assert model_info.engine_type.value == "proxy"
        assert model_info.backend_type.value == "openai"
        assert model_info.languages == ("en",)
        assert model_info.ssml_supported is True
        assert model_info.language_auto_detected is True
        assert model_info.hash_prefix == "hash"
        assert model_info.revision == "rev"
        assert model_info.upstream_id == "upstream"
        assert model_info.warmup is True
        assert model_info.proxy_config == ProxyConfig(
            base_url="https://api.example.com/v1", api_key_env="EXAMPLE_KEY"
        )

    @pytest.mark.parametrize(
        "declaration",
        [
            {},  # absent
            {"upstream_id": None},  # an explicitly null upstream id is no declaration at all
            {"upstream_id": ""},  # empty
            {"upstream_id": "   "},  # whitespace
        ],
    )
    def test_a_blank_or_absent_upstream_id_falls_back_to_the_local_id(self, declaration):
        """An absent, null, empty or whitespace upstream id all mean the local id."""
        model = {"engine_type": "silero", "languages": ["ru"], **declaration}
        data = build(make_settings(models={"one": model}))

        assert [m.upstream_id for m in data.models] == ["one"]

    def test_a_padded_upstream_id_is_trimmed(self):
        """Padding around a non-blank upstream id is trimmed; the name itself stands."""
        data = build(
            make_settings(
                models={
                    "one": {
                        "engine_type": "silero",
                        "languages": ["ru"],
                        "upstream_id": "  padded  ",
                    }
                }
            )
        )

        assert [m.upstream_id for m in data.models] == ["padded"]


class TestVoices:
    def test_a_voice_is_addressed_by_model_id_and_voice_name(self):
        """The advertised id keeps the form clients already use."""
        data = build(make_settings())

        assert [voice.id for voice in data.voices] == ["plain-aidar"]

    def test_enabled_voices_reach_the_data_exactly_as_declared(self):
        """A Voice's declared fields travel; a blank speaker falls back to its name."""
        data = build(
            make_settings(
                models={
                    "plain": {
                        "engine_type": "silero",
                        "languages": ["ru"],
                        "voices": [
                            {
                                "name": "aidar",
                                "speaker": "  aidar_speaker  ",
                                "ref_audio": "voice.mp3",
                                "ref_text": "hello",
                                "instruct": "speak warmly",
                                "warmup": True,
                            },
                            {"name": "baya", "speaker": "   "},
                        ],
                    }
                }
            )
        )

        aidar, baya = data.voices
        assert aidar.id == "plain-aidar"
        assert aidar.name == "aidar"
        assert aidar.speaker == "aidar_speaker"
        assert aidar.model_id == "plain"
        assert aidar.ref_audio == "voice.mp3"
        assert aidar.ref_text == "hello"
        assert aidar.instruct == "speak warmly"
        assert aidar.warmup is True
        assert baya.speaker == "baya"
        assert baya.ref_audio is None
        assert baya.ref_text is None
        assert baya.instruct is None
        assert baya.warmup is False


class TestVoiceNormalizations:
    def test_a_voice_carries_its_per_language_and_text_format_normalization(self):
        """The normalization block holds one override per Language and Text Format."""
        data = build(
            make_settings(
                models={
                    "plain": {
                        "engine_type": "silero",
                        "languages": ["ru"],
                        "voices": [
                            {
                                "name": "aidar",
                                "normalization": {
                                    "ru": {
                                        "text": {
                                            "enabled": True,
                                            "type": "openai",
                                            "prompt_id": "ru_text",
                                        },
                                        "ssml": {"enabled": False, "type": "simple"},
                                    }
                                },
                            }
                        ],
                    }
                }
            )
        )

        by_format = {vn.text_format: vn for vn in data.voice_normalizations}
        assert set(by_format) == {TextFormat.TEXT, TextFormat.SSML}

        text_override = by_format[TextFormat.TEXT]
        assert text_override.voice_id == "plain-aidar"
        assert text_override.language == "ru"
        assert text_override.enabled is True
        assert text_override.type is NormalizationType.OPENAI
        assert text_override.prompt_id == "ru_text"

        ssml_override = by_format[TextFormat.SSML]
        assert ssml_override.enabled is False
        assert ssml_override.type is NormalizationType.SIMPLE
        assert ssml_override.prompt_id is None


class TestPrompts:
    def test_prompt_registry_entries_become_prompts_keyed_by_their_id(self):
        """The registry key is the Prompt id; text and model come from its entry."""
        data = build(
            make_settings(
                prompts={
                    "ru_text": {"text": "Normalize digits", "model": "qwen3.5:4b"},
                    "en_text": {"text": "Expand abbreviations", "model": "gpt-4o"},
                }
            )
        )

        assert isinstance(data.prompts, tuple)
        assert {prompt.id: (prompt.text, prompt.model) for prompt in data.prompts} == {
            "ru_text": ("Normalize digits", "qwen3.5:4b"),
            "en_text": ("Expand abbreviations", "gpt-4o"),
        }

    def test_an_absent_prompt_registry_yields_an_empty_tuple(self):
        data = build(make_settings())

        assert data.prompts == ()
        assert isinstance(data.prompts, tuple)


class TestEveryCollectionIsATuple:
    def test_models_voices_voice_normalizations_and_prompts_are_tuples(self):
        data = build(
            make_settings(
                models={
                    "plain": {
                        "engine_type": "silero",
                        "languages": ["ru"],
                        "voices": [
                            {
                                "name": "aidar",
                                "normalization": {"ru": {"text": {"enabled": True}}},
                            }
                        ],
                    }
                }
            )
        )

        assert isinstance(data.models, tuple)
        assert isinstance(data.voices, tuple)
        assert isinstance(data.voice_normalizations, tuple)
        assert isinstance(data.prompts, tuple)


class TestDisabledModelInfos:
    def test_a_disabled_model_contributes_no_model_info_voice_or_voice_normalization(self):
        """A disabled Model Info and its Voices and overrides are dropped."""
        data = build(
            make_settings(
                models={
                    "served": {
                        "engine_type": "silero",
                        "languages": ["ru"],
                        "voices": [
                            {"name": "aidar", "normalization": {"ru": {"text": {"enabled": True}}}}
                        ],
                    },
                    "hidden": {
                        "engine_type": "silero",
                        "languages": ["de"],
                        "enabled": False,
                        "voices": [
                            {
                                "name": "ghost",
                                "normalization": {"de": {"text": {"enabled": True}}},
                            }
                        ],
                    },
                }
            )
        )

        assert [model.id for model in data.models] == ["served"]
        assert [voice.id for voice in data.voices] == ["served-aidar"]
        assert [vn.voice_id for vn in data.voice_normalizations] == ["served-aidar"]

    def test_a_disabled_model_flagged_for_warmup_is_reported_and_stays_cold(self):
        """A warm-up flag on a disabled Model Info is named and then dropped."""
        settings = make_settings(
            models={
                "served": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "warmup": True,
                },
                "hidden": {
                    "engine_type": "silero",
                    "languages": ["de"],
                    "enabled": False,
                    "warmup": True,
                },
            }
        )

        with unittest.mock.patch("src.predefined_data.logger.warning") as warning:
            data = build(settings)

        warning.assert_called_once()
        assert "hidden" in str(warning.call_args)
        assert "stays cold" in str(warning.call_args)
        assert [model.id for model in data.models] == ["served"]

    def test_a_consistent_configuration_reports_no_warmup_contradiction(self):
        """An enabled warmed Model and a Voice with Reference Audio need no warning."""
        settings = make_settings(
            models={
                "served": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "warmup": True,
                    "voices": [
                        {
                            "name": "aidar",
                            "ref_audio": "data/voice_profiles/aidar.mp3",
                            "warmup": True,
                        }
                    ],
                },
                "cold": {
                    "engine_type": "silero",
                    "languages": ["en"],
                    "voices": [{"name": "henry"}],
                },
            }
        )

        with unittest.mock.patch("src.predefined_data.logger.warning") as warning:
            data = build(settings)

        warning.assert_not_called()
        assert [model.id for model in data.models] == ["served", "cold"]

    def test_a_disabled_model_flagged_for_warmup_does_not_stop_others_warming(self):
        """The disabled flag is reported without changing Enabled Models' flags."""
        settings = make_settings(
            models={
                "served": {"engine_type": "silero", "languages": ["ru"], "warmup": True},
                "hidden": {
                    "engine_type": "silero",
                    "languages": ["de"],
                    "enabled": False,
                    "warmup": True,
                },
            }
        )

        with unittest.mock.patch("src.predefined_data.logger.warning"):
            data = build(settings)

        served = next(model for model in data.models if model.id == "served")
        assert served.warmup is True


class TestWarmupFlags:
    def test_warmup_flags_are_carried_onto_model_infos_and_voices(self):
        """The flags in config.yml, not id lists, decide what is warm."""
        data = build(
            make_settings(
                models={
                    "eager": {
                        "engine_type": "silero",
                        "languages": ["ru"],
                        "warmup": True,
                        "voices": [
                            {"name": "aidar", "warmup": True},
                            {"name": "baya"},
                        ],
                    },
                    "lazy": {
                        "engine_type": "silero",
                        "languages": ["en"],
                        "voices": [{"name": "henry", "warmup": True}],
                    },
                }
            )
        )

        models = {model.id: model for model in data.models}
        voices = {voice.id: voice for voice in data.voices}

        assert models["eager"].warmup is True
        assert models["lazy"].warmup is False
        assert voices["eager-aidar"].warmup is True
        assert voices["eager-baya"].warmup is False
        assert voices["lazy-henry"].warmup is True


PROXY_KEY_VARIABLE = "TTS_HUB_PROXY_KEY"
"""The process environment variable the proxy test models name for their key."""


def proxy_settings(*, model=None):
    """Settings holding one enabled Proxy Model Info, with fields overridden as needed."""
    declared = {
        "engine_type": "proxy",
        "backend_type": "openai",
        "languages": ["en"],
        "upstream_id": "tts-1-hd",
        "proxy_config": {
            "base_url": "https://api.openai.com/v1",
            "api_key_env": PROXY_KEY_VARIABLE,
        },
    }
    declared.update(model or {})
    return make_settings(models={"proxy_model": declared})


class TestProxyValidation:
    """An enabled Proxy Model Info with unusable provider configuration fails startup."""

    def test_a_valid_enabled_proxy_model_passes(self, monkeypatch):
        """A complete proxy entry with its key in the process environment is accepted."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        assert build(proxy_settings()) is not None

    def test_a_missing_proxy_config_fails_naming_the_model_and_field(self, monkeypatch):
        """Without a service to connect to the entry cannot be served."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        with pytest.raises(ValueError) as exc_info:
            build(proxy_settings(model={"proxy_config": None}))

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "proxy_config" in message

    @pytest.mark.parametrize(
        "base_url", ["", "   ", "ftp://api.example.com/v1", "not-a-url", "http://"]
    )
    def test_a_blank_or_non_http_base_url_fails(self, monkeypatch, base_url):
        """Only a non-blank http(s) URL names a provider endpoint."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(
            model={"proxy_config": {"base_url": base_url, "api_key_env": PROXY_KEY_VARIABLE}}
        )

        with pytest.raises(ValueError) as exc_info:
            build(settings)

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "base_url" in message

    def test_an_http_base_url_passes(self, monkeypatch):
        """Plain http is accepted alongside https, as an OpenAI-compatible service may use it."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(
            model={
                "proxy_config": {
                    "base_url": "http://localhost:8080/v1",
                    "api_key_env": PROXY_KEY_VARIABLE,
                }
            }
        )

        assert build(settings) is not None

    @pytest.mark.parametrize("variable", ["", "   "])
    def test_a_blank_api_key_env_fails(self, monkeypatch, variable):
        """A blank variable name cannot identify a key to read."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(
            model={
                "proxy_config": {"base_url": "https://api.openai.com/v1", "api_key_env": variable}
            }
        )

        with pytest.raises(ValueError) as exc_info:
            build(settings)

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "api_key_env" in message

    @pytest.mark.parametrize("value", [None, "", "  "])
    def test_an_unset_or_empty_named_variable_fails(self, monkeypatch, value):
        """The named variable must hold a non-empty value in the process environment."""
        if value is None:
            monkeypatch.delenv(PROXY_KEY_VARIABLE, raising=False)
        else:
            monkeypatch.setenv(PROXY_KEY_VARIABLE, value)

        with pytest.raises(ValueError) as exc_info:
            build(proxy_settings())

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "api_key_env" in message
        assert PROXY_KEY_VARIABLE in message

    def test_a_key_only_in_dotenv_does_not_satisfy_api_key_env(self, monkeypatch, tmp_path):
        """Validation reads the process environment, never .env or a standard-name variable."""
        (tmp_path / ".env").write_text(f"{PROXY_KEY_VARIABLE}=sk-from-dotenv\n")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-standard-name")
        monkeypatch.delenv(PROXY_KEY_VARIABLE, raising=False)

        with pytest.raises(ValueError) as exc_info:
            build(proxy_settings())

        assert PROXY_KEY_VARIABLE in str(exc_info.value)

    def test_a_padded_variable_name_is_read_literally(self, monkeypatch):
        """The engine resolves the name as written, so validation must do the same."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(
            model={
                "proxy_config": {
                    "base_url": "https://api.openai.com/v1",
                    "api_key_env": f" {PROXY_KEY_VARIABLE} ",
                }
            }
        )

        with pytest.raises(ValueError) as exc_info:
            build(settings)

        assert PROXY_KEY_VARIABLE in str(exc_info.value)

    @pytest.mark.parametrize("upstream_id", [None, "", "   "])
    def test_an_undeclared_upstream_id_fails(self, monkeypatch, upstream_id):
        """The fallback to the local id is not an acceptable provider model name."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        with pytest.raises(ValueError) as exc_info:
            build(proxy_settings(model={"upstream_id": upstream_id}))

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "upstream_id" in message

    def test_every_fault_is_reported_in_one_error(self, monkeypatch):
        """An operator fixing a configuration sees every Model Info and field at once."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = make_settings(
            models={
                "first": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                },
                "second": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                    "upstream_id": "tts-1",
                    "proxy_config": {"base_url": "ftp://api.example.com/v1", "api_key_env": ""},
                },
                "healthy": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                    "upstream_id": "tts-1-hd",
                    "proxy_config": {
                        "base_url": "https://api.openai.com/v1",
                        "api_key_env": PROXY_KEY_VARIABLE,
                    },
                },
            }
        )

        with pytest.raises(ValueError) as exc_info:
            build(settings)

        message = str(exc_info.value)
        for expected in (
            "first",
            "second",
            "proxy_config",
            "upstream_id",
            "base_url",
            "api_key_env",
        ):
            assert expected in message, f"{expected} missing from: {message}"
        assert "healthy" not in message

    def test_a_disabled_proxy_model_is_not_checked(self, monkeypatch):
        """A staged entry with no key and no Upstream Id stays inert until enabled."""
        monkeypatch.delenv(PROXY_KEY_VARIABLE, raising=False)
        settings = proxy_settings(model={"enabled": False, "upstream_id": None})

        assert build(settings) is not None

    def test_ssml_support_is_not_checked(self, monkeypatch):
        """SSML is refused later at request time, not by proxy configuration validation."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        assert build(proxy_settings(model={"ssml_supported": True})) is not None

    def test_a_non_proxy_model_with_a_proxy_config_is_not_checked(self, monkeypatch):
        """Only Proxy Model Infos are in scope, whatever configuration another family carries."""
        monkeypatch.delenv(PROXY_KEY_VARIABLE, raising=False)
        settings = proxy_settings(model={"engine_type": "silero", "backend_type": "torch"})

        assert build(settings) is not None

    def test_a_backend_without_an_engine_is_not_checked(self, monkeypatch):
        """An unsupported family/backend pair is refused later, when its engine is built."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        assert build(proxy_settings(model={"backend_type": "torch"})) is not None
