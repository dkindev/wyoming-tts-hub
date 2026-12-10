"""The builder is the one way startup obtains the Predefined Data it serves.

Assembly tests live here: which Model Infos are served, how Voices,
VoiceNormalizations and Prompts are built, disabled entries dropped, Upstream Id
fallback, tuple collections, and the disabled-model warm-up warning.
"""

import unittest.mock
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.config import (
    NormalizationSettings,
    PromptConfig,
    Settings,
    TextFormatNormalizationSettings,
)
from src.predefined_data import PredefinedConfigDataBuilder
from src.tts.models import NormalizationType, ProxyConfig, TextFormat

REPO_ROOT = Path(__file__).resolve().parent.parent
"""The checkout the shipped configuration files live in."""


def shipped_config() -> dict:
    """The settings the project ships, as Settings would read them."""
    return yaml.safe_load((REPO_ROOT / "config.yml").read_text())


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
                prompts={"ru_text": {"text": "t", "model": "m"}},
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
                },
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

    def test_a_proxy_only_failure_keeps_its_heading(self, monkeypatch):
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        with pytest.raises(ValueError) as exc_info:
            build(proxy_settings(model={"proxy_config": None}))

        assert str(exc_info.value).startswith("Invalid proxy Model Info(s): ")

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


REGISTRY_PROMPT = {"ru_text": {"text": "t", "model": "m"}}
"""A Prompt registry entry declaring the id `ru_text`."""


def served_model_with_normalization(normalization, *, enabled=True):
    """One served Model Info whose `aidar` Voice carries this normalization block."""
    return {
        "plain": {
            "engine_type": "silero",
            "languages": ["ru"],
            "enabled": enabled,
            "voices": [{"name": "aidar", "normalization": normalization}],
        }
    }


def openai_override(prompt_id):
    """A per-Voice LLM normalization override naming a Prompt id."""
    return {"ru": {"text": {"enabled": True, "type": "openai", "prompt_id": prompt_id}}}


class TestPromptValidation:
    """A reference to a Prompt id the builder holds no Prompt for fails startup.

    Both homes of a reference are checked in one pass — the server-wide
    normalization settings and a served Voice's normalization, both in
    config.yml — so one error names every offender rather than failing at the
    first: an operator fixing a typo should see all of them at once. The check
    is against the Prompts the builder itself assembled from the registry. A
    reference on a disabled Model Info is not validated.

    This is not the same as a request that resolves no prompt at all. There, no
    reference was made — nothing was configured for that Language — and that
    stays a quiet "normalization off" rather than an error.
    """

    def test_references_to_assembled_prompts_do_not_raise(self):
        data = build(
            make_settings(
                prompts=REGISTRY_PROMPT,
                normalization={"text": {"prompts": {"ru": "ru_text"}}},
                models=served_model_with_normalization(openai_override("ru_text")),
            )
        )

        assert data is not None

    def test_an_absent_reference_is_not_an_offender_even_with_no_prompts(self):
        """A normalization with no prompt id is not checked, even with no Prompts."""
        data = build(make_settings(models=served_model_with_normalization(openai_override(None))))

        assert data is not None

    def test_a_prompt_only_failure_keeps_its_heading(self):
        with pytest.raises(ValueError) as exc_info:
            build(make_settings(normalization={"text": {"prompts": {"ru": "ghost"}}}))

        assert str(exc_info.value).startswith("Undeclared prompt id(s): ")

    def test_a_dangling_server_wide_reference_fails_startup_and_names_where_it_sits(self):
        with pytest.raises(ValueError) as exc_info:
            build(
                make_settings(
                    prompts=REGISTRY_PROMPT,
                    normalization={"text": {"prompts": {"ru": "ghost"}}},
                )
            )

        message = str(exc_info.value)
        assert "normalization.text.prompts.ru" in message
        assert "ghost" in message

    @pytest.mark.parametrize("text_format", ["text", "ssml"])
    def test_a_dangling_server_wide_reference_is_checked_for_every_text_format(self, text_format):
        with pytest.raises(ValueError) as exc_info:
            build(make_settings(normalization={text_format: {"prompts": {"ru": "ghost"}}}))

        message = str(exc_info.value)
        assert f"normalization.{text_format}.prompts.ru" in message
        assert "ghost" in message

    def test_a_dangling_voice_normalization_reference_fails_startup_and_names_the_voice_and_field(
        self,
    ):
        with pytest.raises(ValueError) as exc_info:
            build(
                make_settings(
                    prompts=REGISTRY_PROMPT,
                    models=served_model_with_normalization(openai_override("ghost")),
                )
            )

        message = str(exc_info.value)
        assert "voice 'plain-aidar'" in message
        assert "prompt_id" in message
        assert "ghost" in message

    def test_the_voice_reference_names_the_language_and_text_format_it_sits_under(self):
        normalization = {"ru": {"ssml": {"enabled": True, "prompt_id": "ghost"}}}

        with pytest.raises(ValueError) as exc_info:
            build(make_settings(models=served_model_with_normalization(normalization)))

        message = str(exc_info.value)
        assert "voice 'plain-aidar'" in message
        assert "normalization.ru.ssml.prompt_id" in message
        assert "ghost" in message

    def test_every_dangling_reference_is_reported_in_one_error(self):
        with pytest.raises(ValueError) as exc_info:
            build(
                make_settings(
                    prompts=REGISTRY_PROMPT,
                    normalization={
                        "text": {"prompts": {"ru": "ghost-a"}},
                        "ssml": {"prompts": {"en": "ghost-b"}},
                    },
                    models=served_model_with_normalization(openai_override("ghost-c")),
                )
            )

        message = str(exc_info.value)
        for offender in (
            "normalization.text.prompts.ru",
            "normalization.ssml.prompts.en",
            "voice 'plain-aidar'",
            "prompt_id",
            "ghost-a",
            "ghost-b",
            "ghost-c",
        ):
            assert offender in message, f"{offender} missing from: {message}"

    def test_a_reference_on_a_disabled_model_info_is_not_validated(self):
        """A staged Voice's dangling Prompt stays inert until its Model Info is enabled."""
        data = build(
            make_settings(
                models=served_model_with_normalization(openai_override("ghost"), enabled=False)
            )
        )

        assert data.models == ()
        assert data.voice_normalizations == ()

    def test_dangling_references_are_aggregated_with_every_other_startup_fault(self, monkeypatch):
        """One startup error names every fatal check, not just the prompt references."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = make_settings(
            prompts=REGISTRY_PROMPT,
            normalization={"text": {"prompts": {"ru": "ghost-server"}}},
            models={
                "broken_proxy": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                    "proxy_config": None,
                },
                **served_model_with_normalization(openai_override("ghost-voice")),
                "hidden": {
                    "engine_type": "silero",
                    "languages": ["de"],
                    "enabled": False,
                    "warmup": True,
                },
            },
        )

        with unittest.mock.patch("src.predefined_data.logger.warning") as warning:
            with pytest.raises(ValueError) as exc_info:
                build(settings)

        message = str(exc_info.value)
        for offender in (
            "broken_proxy",
            "proxy_config",
            "upstream_id",
            "normalization.text.prompts.ru",
            "ghost-server",
            "voice 'plain-aidar'",
            "prompt_id",
            "ghost-voice",
        ):
            assert offender in message, f"{offender} missing from: {message}"
        assert "hidden" not in message
        warning.assert_not_called()


class TestUnreachablePrompts:
    """A server-wide Prompt keyed by a Language no served Model Info declares.

    Reported rather than refused: an unreachable prompt is inert, so the server
    still synthesizes, and a prompt for a Language no served Model Info declares
    yet is a staged configuration rather than a mistake. What it must not be is
    silent — the symptom otherwise is text that quietly comes back unnormalized.

    Only server-wide per-Language prompts are considered, not a Voice's own
    references. Only Model Infos the instance serves are consulted: a Language
    declared by one it does not serve leaves its prompt unused until that Model
    Info is activated.
    """

    @staticmethod
    def build_capturing_warnings(settings):
        """Build, returning the warnings emitted; raising anything fatal."""
        with unittest.mock.patch("src.predefined_data.logger.warning") as warning:
            build(settings)
        return warning

    @staticmethod
    def unreachable_calls(warning):
        """The warnings about prompts keyed by an undeclared Language."""
        return [
            call
            for call in warning.call_args_list
            if "keyed by a" in call.args[0] and "Language no Model Info" in call.args[0]
        ]

    def test_a_prompt_for_a_served_language_is_not_reported(self):
        warning = self.build_capturing_warnings(
            make_settings(
                prompts={"ru_text": {"text": "t", "model": "m"}},
                normalization={"text": {"prompts": {"ru": "ru_text"}}},
            )
        )

        assert self.unreachable_calls(warning) == []

    def test_a_prompt_keyed_by_a_language_no_served_model_info_declares_warns_without_blocking(
        self,
    ):
        """The prompt is written but can never be selected; startup is not refused."""
        warning = self.build_capturing_warnings(
            make_settings(
                prompts={"ru_text": {"text": "t", "model": "m"}},
                normalization={"text": {"prompts": {"ru_RU": "ru_text"}}},
            )
        )

        reported = self.unreachable_calls(warning)
        assert len(reported) == 1
        assert reported[0].kwargs["languages"] == "ru_RU"
        assert reported[0].kwargs["text_format"] == "text"

    def test_it_is_reported_per_text_format(self):
        warning = self.build_capturing_warnings(
            make_settings(
                prompts={
                    "ru_text": {"text": "t", "model": "m"},
                    "en_text": {"text": "t", "model": "m"},
                },
                normalization={
                    "text": {"prompts": {"ru": "ru_text"}},
                    "ssml": {"prompts": {"en_US": "en_text"}},
                },
            )
        )

        reported = self.unreachable_calls(warning)
        assert len(reported) == 1
        assert reported[0].kwargs["text_format"] == "ssml"
        assert reported[0].kwargs["languages"] == "en_US"

    def test_a_prompt_keyed_by_a_locale_is_reported(self):
        """Prompts are keyed by the Language itself, not by a locale with a region suffix."""
        warning = self.build_capturing_warnings(
            make_settings(
                prompts={"ru_text": {"text": "t", "model": "m"}},
                normalization={"text": {"prompts": {"ru_RU": "ru_text"}}},
            )
        )

        assert self.unreachable_calls(warning)[0].kwargs["languages"] == "ru_RU"

    def test_no_prompts_reports_nothing(self):
        warning = self.build_capturing_warnings(make_settings())

        assert self.unreachable_calls(warning) == []

    def test_a_prompt_for_a_model_this_instance_does_not_serve_is_reported(self):
        """A Language declared by a disabled Model Info leaves its prompt unused.

        It can become reachable when that Model Info is enabled; that makes it
        staged configuration, which is reported rather than rejected.
        """
        settings = make_settings(
            prompts={
                "ru_text": {"text": "t", "model": "m"},
                "en_text": {"text": "t", "model": "m"},
            },
            normalization={"text": {"prompts": {"ru": "ru_text", "en": "en_text"}}},
            models={
                "v5_6_ru": {"engine_type": "silero", "languages": ["ru"], "voices": []},
                "v3_en": {
                    "engine_type": "silero",
                    "languages": ["en"],
                    "voices": [],
                    "enabled": False,
                },
            },
        )

        warning = self.build_capturing_warnings(settings)

        reported = self.unreachable_calls(warning)
        assert len(reported) == 1
        assert reported[0].kwargs["languages"] == "en"
        assert reported[0].kwargs["text_format"] == "text"

    def test_theshipped_configuration_has_no_unreachable_prompt(self):
        """The configuration the project ships would start without this warning."""
        shipped = shipped_config()
        settings = Settings(
            models=shipped["models"],
            prompts={k: PromptConfig(**v) for k, v in shipped["prompts"].items()},
            normalization=NormalizationSettings(
                text=TextFormatNormalizationSettings(**shipped["normalization"]["text"]),
                ssml=TextFormatNormalizationSettings(**shipped["normalization"]["ssml"]),
                openai=shipped["normalization"].get("openai") or {},
                timeout=shipped["normalization"].get("timeout", 5),
                max_concurrent_sentences_per_request=shipped["normalization"].get(
                    "max_concurrent_sentences_per_request", 2
                ),
            ),
            _env_file=None,
        )

        warning = self.build_capturing_warnings(settings)

        assert self.unreachable_calls(warning) == []


class TestDuplicateVoiceIds:
    """Two served Models deriving the same Voice id would silently overwrite.

    A Voice id is `<model id>-<voice name>`; a collision across served Model
    Infos would make one Voice shadow the other in discovery and synthesis.
    A disabled Model Info contributes no Voice, so it cannot collide.
    """

    def test_two_served_models_deriving_the_same_voice_id_fails_naming_id_and_both_declarations(
        self,
    ):
        settings = make_settings(
            models={
                "a": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "voices": [{"name": "b-c"}],
                },
                "a-b": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "voices": [{"name": "c"}],
                },
            }
        )

        with pytest.raises(ValueError) as exc_info:
            build(settings)

        message = str(exc_info.value)
        for expected in (
            "a-b-c",  # the shared Voice id
            "Model 'a'",
            "Voice 'b-c'",
            "Model 'a-b'",
            "Voice 'c'",
        ):
            assert expected in message, f"{expected} missing from: {message}"

    def test_a_disabled_model_does_not_collide_with_a_served_voice_id(self):
        settings = make_settings(
            models={
                "a": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "voices": [{"name": "b-c"}],
                },
                "a-b": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "enabled": False,
                    "voices": [{"name": "c"}],
                },
            }
        )

        data = build(settings)

        assert [voice.id for voice in data.voices] == ["a-b-c"]

    def test_the_duplicate_voice_id_fault_aggregates_with_every_other_startup_fault(
        self, monkeypatch
    ):
        """One startup error names every fatal check, not just the duplicate id."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = make_settings(
            normalization={"text": {"prompts": {"ru": "ghost"}}},
            models={
                **{
                    "a": {
                        "engine_type": "silero",
                        "languages": ["ru"],
                        "voices": [{"name": "b-c"}],
                    },
                    "a-b": {
                        "engine_type": "silero",
                        "languages": ["ru"],
                        "voices": [{"name": "c"}],
                    },
                },
                "broken_proxy": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                    "proxy_config": None,
                },
            },
        )

        with pytest.raises(ValueError) as exc_info:
            build(settings)

        message = str(exc_info.value)
        for offender in (
            "a-b-c",
            "normalization.text.prompts.ru",
            "ghost",
            "broken_proxy",
            "proxy_config",
        ):
            assert offender in message, f"{offender} missing from: {message}"


class TestUnknownTextFormatKeys:
    """An unknown Text Format key under a served Voice would silently drop.

    The inner per-Language mapping is keyed by Text Format (`text`, `ssml`); a
    key naming no Text Format can never produce a VoiceNormalization, so it
    must fail startup rather than vanish. Unknown keys on a disabled Model
    Info are inert.
    """

    def test_an_unknown_text_format_key_under_a_served_voice_fails_naming_model_voice_language_and_key(
        self,
    ):
        normalization = {"ru": {"text": {"enabled": True}, "markdown": {"enabled": True}}}
        settings = make_settings(models=served_model_with_normalization(normalization))

        with pytest.raises(ValueError) as exc_info:
            build(settings)

        message = str(exc_info.value)
        for expected in (
            "Model 'plain'",
            "Voice 'aidar'",
            "Language 'ru'",
            "key 'markdown'",
            "markdown",
        ):
            assert expected in message, f"{expected} missing from: {message}"

    def test_every_unknown_text_format_key_is_reported_in_one_error(self):
        normalization = {
            "ru": {"markdown": {"enabled": True}, "plain": {"enabled": True}},
            "en": {"text": {"enabled": True}, "rtf": {"enabled": True}},
        }
        settings = make_settings(
            models={
                "plain": {
                    "engine_type": "silero",
                    "languages": ["ru", "en"],
                    "voices": [{"name": "aidar", "normalization": normalization}],
                }
            }
        )

        with pytest.raises(ValueError) as exc_info:
            build(settings)

        message = str(exc_info.value)
        for expected in (
            ("ru", "markdown"),
            ("ru", "plain"),
            ("en", "rtf"),
        ):
            language, key = expected
            assert f"Language '{language}'" in message
            assert f"key '{key}'" in message, f"{key} missing from: {message}"
        assert "key 'text'" not in message

    def test_the_unknown_text_format_fault_aggregates_with_every_other_startup_fault(
        self, monkeypatch
    ):
        """One startup error names every fatal check, not just the unknown key."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = make_settings(
            prompts=REGISTRY_PROMPT,
            normalization={"ssml": {"prompts": {"ru": "ghost-server"}}},
            models={
                **served_model_with_normalization({"ru": {"markdown": {"enabled": True}}}),
                "broken_proxy": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                    "proxy_config": None,
                },
            },
        )

        with pytest.raises(ValueError) as exc_info:
            build(settings)

        message = str(exc_info.value)
        for offender in (
            "Model 'plain'",
            "Voice 'aidar'",
            "Language 'ru'",
            "key 'markdown'",
            "normalization.ssml.prompts.ru",
            "ghost-server",
            "broken_proxy",
            "proxy_config",
        ):
            assert offender in message, f"{offender} missing from: {message}"

    def test_an_unknown_text_format_key_on_a_disabled_model_info_is_not_validated(self):
        """A staged Voice's unknown key stays inert until its Model Info is enabled."""
        normalization = {"ru": {"markdown": {"enabled": True}}}
        settings = make_settings(
            models=served_model_with_normalization(normalization, enabled=False)
        )

        data = build(settings)

        assert data.voice_normalizations == ()

    def test_known_text_and_ssml_keys_are_accepted(self):
        normalization = {"ru": {"text": {"enabled": True}, "ssml": {"enabled": False}}}
        settings = make_settings(models=served_model_with_normalization(normalization))

        data = build(settings)

        assert {vn.text_format for vn in data.voice_normalizations} == {
            TextFormat.TEXT,
            TextFormat.SSML,
        }


class TestUndeclaredNormalizationLanguages:
    """A served VoiceNormalization naming a Language its Model Info doesn't declare.

    Reported rather than refused: the override can never be selected, because a
    request's Language is validated against the Model Info. Only served Model
    Infos are consulted; disabled ones are inert.
    """

    @staticmethod
    def build_capturing_warnings(settings):
        """Build, returning the warnings emitted; raising anything fatal."""
        with unittest.mock.patch("src.predefined_data.logger.warning") as warning:
            build(settings)
        return warning

    @staticmethod
    def undeclared_calls(warning):
        """The warnings about a normalization Language no Model Info declares."""
        return [
            call
            for call in warning.call_args_list
            if "can never be selected" in call.args[0] and "Language" in call.args[0]
        ]

    def test_a_served_voice_normalization_naming_an_undeclared_language_warns_without_blocking(
        self,
    ):
        normalization = {"fr": {"text": {"enabled": True}}}  # model declares ru
        warning = self.build_capturing_warnings(
            make_settings(models=served_model_with_normalization(normalization))
        )

        reported = self.undeclared_calls(warning)
        assert len(reported) == 1
        assert reported[0].kwargs["voice_id"] == "plain-aidar"
        assert reported[0].kwargs["model_id"] == "plain"
        assert reported[0].kwargs["language"] == "fr"

    def test_the_warning_names_the_declared_languages(self):
        normalization = {"fr": {"text": {"enabled": True}}}
        warning = self.build_capturing_warnings(
            make_settings(
                models={
                    "plain": {
                        "engine_type": "silero",
                        "languages": ["ru", "en"],
                        "voices": [{"name": "aidar", "normalization": normalization}],
                    }
                }
            )
        )

        reported = self.undeclared_calls(warning)
        assert reported[0].kwargs["declared"] == "ru, en"

    def test_a_normalization_language_the_model_info_declares_is_not_reported(self):
        normalization = {"ru": {"text": {"enabled": True}}}
        warning = self.build_capturing_warnings(
            make_settings(models=served_model_with_normalization(normalization))
        )

        assert self.undeclared_calls(warning) == []

    def test_a_language_with_no_text_format_override_is_not_reported(self):
        """An empty per-Language block creates no VoiceNormalization naming it."""
        normalization = {"fr": {}}
        warning = self.build_capturing_warnings(
            make_settings(models=served_model_with_normalization(normalization))
        )

        assert self.undeclared_calls(warning) == []

    def test_one_voice_language_reports_once_across_text_formats(self):
        normalization = {"fr": {"text": {"enabled": True}, "ssml": {"enabled": True}}}
        warning = self.build_capturing_warnings(
            make_settings(models=served_model_with_normalization(normalization))
        )

        assert len(self.undeclared_calls(warning)) == 1

    def test_a_disabled_model_info_is_not_checked(self):
        normalization = {"fr": {"text": {"enabled": True}, "markdown": {"enabled": True}}}
        warning = self.build_capturing_warnings(
            make_settings(models=served_model_with_normalization(normalization, enabled=False))
        )

        warning.assert_not_called()

    def test_warnings_are_emitted_only_when_the_build_succeeds(self):
        """A fatal check failing suppresses every warning; the error carries every offender."""
        normalization = {
            "fr": {"text": {"enabled": True}},  # undeclared Language
            "ru": {"markdown": {"enabled": True}},  # unknown Text Format key
        }
        settings = make_settings(models=served_model_with_normalization(normalization))

        with unittest.mock.patch("src.predefined_data.logger.warning") as warning:
            with pytest.raises(ValueError):
                build(settings)

        warning.assert_not_called()


class TestWarningsOnlyAfterValidation:
    """No warning is emitted from a build that failed a fatal check.

    Every fatal startup check lives in `build()`, and all warnings — including
    the disabled-model warm-up warning from assembly and unreachable-Prompt
    reports — are deferred until validation has passed. A failed build emits
    only the aggregated error.
    """

    def test_warnings_are_emitted_only_when_every_fatal_check_passes(self):
        """A disabled warmed Model and an unreachable Prompt report once nothing is fatal."""
        settings = make_settings(
            prompts={"en_text": {"text": "t", "model": "m"}},
            normalization={"text": {"prompts": {"en": "en_text"}}},
            models={
                **served_model_with_normalization(None),
                "hidden": {
                    "engine_type": "silero",
                    "languages": ["de"],
                    "enabled": False,
                    "warmup": True,
                },
            },
        )

        with unittest.mock.patch("src.predefined_data.logger.warning") as warning:
            build(settings)

        emitted = [call.args[0] for call in warning.call_args_list]
        assert any("stays cold" in message for message in emitted)
        assert any("keyed by a" in message for message in emitted)

    def test_a_failed_build_emits_only_the_aggregated_error(self, monkeypatch):
        """Fatal checks failing suppress every warning; the error carries every offender."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = make_settings(
            prompts={"en_text": {"text": "t", "model": "m"}},
            normalization={"text": {"prompts": {"en": "en_text", "de": "en_text"}}},
            models={
                "hidden": {
                    "engine_type": "silero",
                    "languages": ["fr"],
                    "enabled": False,
                    "warmup": True,
                },
                "broken_proxy": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                    "proxy_config": None,
                },
            },
        )

        with unittest.mock.patch("src.predefined_data.logger.warning") as warning:
            with pytest.raises(ValueError) as exc_info:
                build(settings)

        message = str(exc_info.value)
        assert "broken_proxy" in message
        warning.assert_not_called()

    def test_a_disabled_model_flagged_for_warmup_warning_is_deferred_until_validation_passes(self):
        """The assembly-time warning is held back; a failed build reports only its error."""
        settings = make_settings(
            models={
                **served_model_with_normalization(openai_override("ghost")),
                "hidden": {
                    "engine_type": "silero",
                    "languages": ["de"],
                    "enabled": False,
                    "warmup": True,
                },
            }
        )

        with unittest.mock.patch("src.predefined_data.logger.warning") as warning:
            with pytest.raises(ValueError):
                build(settings)

        warning.assert_not_called()
