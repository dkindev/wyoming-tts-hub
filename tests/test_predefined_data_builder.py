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

    def test_enabled_model_infos_reach_the_data_exactly_as_declared(self):
        """Every field an Enabled Model Info declares travels into the Model Info."""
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
