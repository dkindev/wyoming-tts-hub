from dataclasses import FrozenInstanceError, fields

import numpy as np
import pytest

from src.tts.models import (
    ENGINE_REPO_URLS,
    BackendType,
    EngineType,
    ModelInfo,
    NormalizationType,
    PredefinedData,
    Prompt,
    TextFormat,
    TtsResult,
    Voice,
    VoiceNormalization,
    resolve_upstream_id,
)
from tests import helpers


class TestEngineType:
    def test_engine_type_has_silero_qwen3_proxy_values(self):
        """EngineType exposes exactly SILERO, QWEN3 and PROXY, with expected values."""
        assert EngineType.SILERO.value == "silero"
        assert EngineType.QWEN3.value == "qwen3"
        assert EngineType.PROXY.value == "proxy"
        assert not hasattr(EngineType, "OPENAI")
        assert not hasattr(EngineType, "QWEN")


class TestBackendType:
    def test_backend_type_exposes_torch_and_openai(self):
        """A Model Info can declare either the local torch runtime or an OpenAI driver."""
        assert BackendType.TORCH.value == "torch"
        assert BackendType.OPENAI.value == "openai"


class TestModelInfo:
    def test_model_info_requires_engine_type(self):
        """ModelInfo.engine_type is required — constructing without it raises TypeError."""
        with pytest.raises(TypeError):
            ModelInfo(id="test_model", upstream_id="test_model")

    def test_model_info_stores_engine_type(self):
        """ModelInfo stores the given engine_type."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, upstream_id="test_model"
        )
        assert model_info.engine_type is EngineType.SILERO

    def test_model_info_accepts_any_engine_type(self):
        """ModelInfo accepts each EngineType member."""
        for engine_type in EngineType:
            model_info = ModelInfo(
                id="test_model", engine_type=engine_type, upstream_id="test_model"
            )
            assert model_info.engine_type is engine_type

    def test_model_info_backend_type_defaults_to_torch(self):
        """A Model Info that declares no backend runs on torch, as shipped models do."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, upstream_id="test_model"
        )
        assert model_info.backend_type is BackendType.TORCH

    def test_model_info_backend_type_can_be_openai(self):
        """A Model Info carries the backend declared for it, independently of its family."""
        model_info = ModelInfo(
            id="test_model",
            engine_type=EngineType.SILERO,
            upstream_id="test_model",
            backend_type=BackendType.OPENAI,
        )
        assert model_info.backend_type is BackendType.OPENAI

    def test_model_info_ssml_supported_defaults_to_false(self):
        """ModelInfo.ssml_supported defaults to False."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, upstream_id="test_model"
        )
        assert model_info.ssml_supported is False

    def test_model_info_ssml_supported_can_be_set_to_true(self):
        """ModelInfo(ssml_supported=True) sets ssml_supported to True."""
        model_info = ModelInfo(
            id="test_model",
            engine_type=EngineType.SILERO,
            ssml_supported=True,
            upstream_id="test_model",
        )
        assert model_info.ssml_supported is True

    def test_model_info_language_auto_detected_defaults_to_false(self):
        """ModelInfo.language_auto_detected defaults to False."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, upstream_id="test_model"
        )
        assert model_info.language_auto_detected is False

    def test_model_info_language_auto_detected_can_be_set_to_true(self):
        """ModelInfo(language_auto_detected=True) sets language_auto_detected to True."""
        model_info = ModelInfo(
            id="test_model",
            engine_type=EngineType.SILERO,
            language_auto_detected=True,
            upstream_id="test_model",
        )
        assert model_info.language_auto_detected is True

    def test_model_info_languages_defaults_to_empty_tuple(self):
        """ModelInfo.languages defaults to an empty tuple."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, upstream_id="test_model"
        )
        assert model_info.languages == ()
        assert isinstance(model_info.languages, tuple)

    def test_model_info_languages_stores_declared_languages(self):
        """ModelInfo stores the declared Languages as a tuple."""
        languages = ("ru", "en")
        model_info = ModelInfo(
            id="test_model",
            engine_type=EngineType.SILERO,
            languages=languages,
            upstream_id="test_model",
        )
        assert model_info.languages == languages
        assert isinstance(model_info.languages, tuple)

    def test_model_info_does_not_normalize_languages(self):
        """ModelInfo keeps what a caller gives it; normalizing is the caller's job."""
        languages = ["ru", "en"]
        model_info = ModelInfo(
            id="test_model",
            engine_type=EngineType.SILERO,
            languages=languages,
            upstream_id="test_model",
        )
        assert model_info.languages is languages

    def test_model_info_warmup_defaults_to_false(self):
        """ModelInfo.warmup defaults to False."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, upstream_id="test_model"
        )
        assert model_info.warmup is False

    def test_model_info_warmup_can_be_set_to_true(self):
        """ModelInfo(warmup=True) sets warmup to True."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, warmup=True, upstream_id="test_model"
        )
        assert model_info.warmup is True

    def test_model_info_hash_prefix_defaults_to_none(self):
        """ModelInfo.hash_prefix defaults to None."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, upstream_id="test_model"
        )
        assert model_info.hash_prefix is None

    def test_model_info_hash_prefix_can_be_set(self):
        """ModelInfo(hash_prefix=...) stores the value."""
        model_info = ModelInfo(
            id="test_model",
            engine_type=EngineType.SILERO,
            hash_prefix="a1b2c3",
            upstream_id="test_model",
        )
        assert model_info.hash_prefix == "a1b2c3"

    def test_model_info_upstream_id_defaults_to_none(self):
        """ModelInfo.upstream_id defaults to None, meaning the id is used upstream."""
        model_info = ModelInfo(id="test_model", engine_type=EngineType.SILERO)
        assert model_info.upstream_id is None

    def test_model_info_keeps_its_existing_positional_field_order(self):
        """A third positional argument still means ssml_supported, not upstream_id."""
        model_info = ModelInfo("test_model", EngineType.SILERO, True)
        assert model_info.ssml_supported is True
        assert model_info.upstream_id is None

    def test_model_info_upstream_id_can_be_set(self):
        """ModelInfo(upstream_id=...) stores the different upstream artifact name."""
        model_info = ModelInfo(
            id="local-model",
            engine_type=EngineType.QWEN3,
            upstream_id="owner/upstream-model",
        )
        assert model_info.upstream_id == "owner/upstream-model"

    def test_model_info_revision_defaults_to_none(self):
        """ModelInfo.revision defaults to None."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, upstream_id="test_model"
        )
        assert model_info.revision is None

    def test_model_info_revision_can_be_set(self):
        """ModelInfo(revision=...) stores the value, separately from hash_prefix."""
        model_info = ModelInfo(
            id="test_model",
            engine_type=EngineType.QWEN3,
            upstream_id="test_model",
            revision="0123456789abcdef",
            hash_prefix="a1b2c3",
        )
        assert model_info.revision == "0123456789abcdef"
        assert model_info.hash_prefix == "a1b2c3"

    def test_model_info_does_not_carry_enabled(self):
        """The retired serving switch is not part of the domain model."""
        assert "enabled" not in ModelInfo.__dataclass_fields__

    def test_model_info_is_frozen(self):
        """ModelInfo dataclass is immutable (frozen)."""
        model_info = ModelInfo(
            id="test_model", engine_type=EngineType.SILERO, upstream_id="test_model"
        )
        with pytest.raises(FrozenInstanceError):
            model_info.engine_type = EngineType.QWEN3


class TestOldModelNamesAreGone:
    """The old names for the entity are not importable, reachable, or callable."""

    def test_the_model_alias_is_no_longer_importable(self):
        """Importing the old class name fails."""
        with pytest.raises(ImportError):
            from src.tts.models import Model  # noqa: F401

    def test_the_engine_no_longer_answers_to_model(self):
        """A TTS Engine answers to model_info only."""
        engine = helpers.FakeTtsEngine(helpers.make_model_info(id="v5_6_ru"))

        assert engine.model_info.id == "v5_6_ru"
        assert not hasattr(engine, "model")

    def test_the_old_builder_name_is_gone(self):
        """The helpers expose make_model_info only."""
        assert not hasattr(helpers, "make_model")

    def test_the_builder_maps_every_declared_field(self):
        """make_model_info carries each declared field onto the value it is given."""
        model_info = helpers.make_model_info(
            id="v3_en",
            engine_type=EngineType.QWEN3,
            upstream_id="owner/upstream-model",
            languages=("en", "ru"),
            language_auto_detected=True,
            ssml_supported=True,
            warmup=True,
            backend_type=BackendType.OPENAI,
        )

        assert model_info == ModelInfo(
            id="v3_en",
            engine_type=EngineType.QWEN3,
            upstream_id="owner/upstream-model",
            languages=("en", "ru"),
            language_auto_detected=True,
            ssml_supported=True,
            warmup=True,
            backend_type=BackendType.OPENAI,
        )


class TestMakeModelInfoUpstreamId:
    """The make_model_info helper supplies a non-blank Upstream Id."""

    def test_an_absent_upstream_id_maps_to_the_local_id(self):
        """make_model_info(upstream_id=None) uses the id as the Upstream Id."""
        assert helpers.make_model_info(id="v3_en").upstream_id == "v3_en"

    def test_an_explicit_upstream_id_passes_through(self):
        """A declared Upstream Id is carried onto the Model Info unchanged."""
        model_info = helpers.make_model_info(id="v3_en", upstream_id="owner/upstream-model")

        assert model_info.upstream_id == "owner/upstream-model"

    @pytest.mark.parametrize("blank", [None, ""])
    def test_a_blank_upstream_id_is_not_forwarded(self, blank):
        """A missing or empty upstream_id is not forwarded; the local id is used."""
        assert helpers.make_model_info(id="v3_en", upstream_id=blank).upstream_id == "v3_en"


class TestResolveUpstreamId:
    """The Upstream Id rule is stated once, on the Model Info domain value."""

    def test_an_absent_upstream_id_resolves_to_the_local_id(self):
        """With no Upstream Id declared, clients and sources use the local id."""
        model_info = ModelInfo(id="local", engine_type=EngineType.SILERO)

        assert resolve_upstream_id(model_info) == "local"

    @pytest.mark.parametrize("declared", ["", "   ", "\t\n"])
    def test_a_blank_upstream_id_resolves_to_the_local_id(self, declared):
        """An empty or whitespace-only declaration is no declaration at all."""
        model_info = ModelInfo(id="local", engine_type=EngineType.SILERO, upstream_id=declared)

        assert resolve_upstream_id(model_info) == "local"

    def test_a_declared_upstream_id_names_the_local_artifact(self):
        """A local model keeps the artifact name it declares, not its local id."""
        model_info = ModelInfo(
            id="local", engine_type=EngineType.QWEN3, upstream_id="owner/upstream-model"
        )

        assert resolve_upstream_id(model_info) == "owner/upstream-model"

    def test_a_declared_upstream_id_names_the_provider_model_a_proxy_delegates_to(self):
        """The same rule resolves the provider model a Proxy asks its service for."""
        model_info = ModelInfo(
            id="local",
            engine_type=EngineType.PROXY,
            backend_type=BackendType.OPENAI,
            upstream_id="tts-1-hd",
        )

        assert resolve_upstream_id(model_info) == "tts-1-hd"


class TestVoice:
    def test_voice_has_all_fields(self):
        """Voice dataclass has id, name, speaker, model_id fields."""
        voice = Voice(
            id="v5_6_ru-aidar",
            name="aidar",
            speaker="aidar",
            model_id="v5_6_ru",
        )
        assert voice.id == "v5_6_ru-aidar"
        assert voice.name == "aidar"
        assert voice.speaker == "aidar"
        assert voice.model_id == "v5_6_ru"

    def test_voice_has_optional_reference_fields(self):
        """Voice can be constructed with reference audio/text and instruct fields."""
        voice = Voice(
            id="v5_6_ru-aidar",
            name="aidar",
            speaker="aidar",
            model_id="v5_6_ru",
            ref_audio="path/to/ref.wav",
            ref_text="reference text",
            instruct="instructive prompt",
        )
        assert voice.ref_audio == "path/to/ref.wav"
        assert voice.ref_text == "reference text"
        assert voice.instruct == "instructive prompt"

    def test_voice_can_be_created_with_only_required_fields(self):
        """Voice can be constructed with only the 4 essential fields."""
        voice = Voice(
            id="v5_6_ru-aidar",
            name="aidar",
            speaker="aidar",
            model_id="v5_6_ru",
        )
        assert voice.id == "v5_6_ru-aidar"
        assert voice.name == "aidar"
        assert voice.speaker == "aidar"
        assert voice.model_id == "v5_6_ru"

    def test_voice_warmup_defaults_to_false(self):
        """Voice.warmup defaults to False."""
        voice = Voice(id="v5_6_ru-aidar", name="aidar", speaker="aidar", model_id="v5_6_ru")
        assert voice.warmup is False

    def test_voice_warmup_can_be_set_to_true(self):
        """Voice(warmup=True) sets warmup to True."""
        voice = Voice(
            id="v5_6_ru-aidar",
            name="aidar",
            speaker="aidar",
            model_id="v5_6_ru",
            warmup=True,
        )
        assert voice.warmup is True

    def test_voice_is_frozen(self):
        """Voice dataclass is immutable (frozen)."""
        voice = Voice(
            id="v5_6_ru-aidar",
            name="aidar",
            speaker="aidar",
            model_id="v5_6_ru",
        )
        with pytest.raises(FrozenInstanceError):
            voice.speaker = "baya"


class TestVoiceNormalization:
    def test_voice_normalization_has_all_fields(self):
        """VoiceNormalization dataclass has voice_id, text_format, language, type, enabled, prompt_id."""
        vn = VoiceNormalization(
            voice_id="v1",
            text_format=TextFormat.TEXT,
            language="ru",
            type=NormalizationType.OPENAI,
            enabled=True,
            prompt_id="p1",
        )
        assert vn.voice_id == "v1"
        assert vn.text_format == TextFormat.TEXT
        assert vn.language == "ru"
        assert vn.type == NormalizationType.OPENAI
        assert vn.enabled is True
        assert vn.prompt_id == "p1"

    def test_voice_normalization_prompt_id_defaults_to_none(self):
        """VoiceNormalization.prompt_id defaults to None."""
        vn = VoiceNormalization(
            voice_id="v1",
            text_format=TextFormat.TEXT,
            language="ru",
            type=NormalizationType.SIMPLE,
            enabled=False,
        )
        assert vn.prompt_id is None

    def test_voice_normalization_is_frozen(self):
        """VoiceNormalization dataclass is immutable (frozen)."""
        vn = VoiceNormalization(
            voice_id="v1",
            text_format=TextFormat.TEXT,
            language="ru",
            type=NormalizationType.SIMPLE,
            enabled=True,
        )
        with pytest.raises(FrozenInstanceError):
            vn.enabled = False


class TestPrompt:
    def test_prompt_carries_id_instruction_text_and_model(self):
        """A Prompt is identified by id and holds its instruction text and LLM model."""
        prompt = Prompt(id="ru_text", text="Normalize digits", model="qwen3.5:4b")

        assert prompt.id == "ru_text"
        assert prompt.text == "Normalize digits"
        assert prompt.model == "qwen3.5:4b"

    def test_prompt_is_frozen(self):
        """A Prompt is an immutable domain value."""
        prompt = Prompt(id="ru_text", text="Normalize digits", model="qwen3.5:4b")

        with pytest.raises(FrozenInstanceError):
            prompt.text = "Something else"


class TestPredefinedData:
    def test_predefined_data_carries_a_tuple_of_prompts(self):
        """The domain data carries the Prompts declared in the config registry."""
        prompts = (Prompt(id="ru_text", text="Normalize digits", model="qwen3.5:4b"),)

        data = PredefinedData(models=(), voices=(), prompts=prompts)

        assert data.prompts == prompts
        assert isinstance(data.prompts, tuple)

    def test_predefined_data_defaults_to_no_prompts(self):
        """A PredefinedData that declares no Prompts carries none."""
        assert PredefinedData(models=(), voices=()).prompts is None

    def test_predefined_data_has_a_tuple_of_models_and_voices(self):
        """PredefinedData holds an immutable snapshot of its Models and Voices."""
        models = (ModelInfo(id="v3_en", engine_type=EngineType.SILERO, upstream_id="v3_en"),)
        voices = (
            Voice(
                id="en_US-v3_en-en_0",
                name="en_0",
                speaker="en_0",
                model_id="v3_en",
            ),
        )
        data = PredefinedData(models=models, voices=voices)
        assert data.models == models
        assert data.voices == voices
        assert isinstance(data.models, tuple)
        assert isinstance(data.voices, tuple)

    def test_predefined_data_carries_a_tuple_of_normalizations(self):
        """The optional normalization collection is a tuple too, when present."""
        normalizations = (
            VoiceNormalization(
                voice_id="v5_6_ru-aidar",
                text_format=TextFormat.TEXT,
                language="ru",
                type=NormalizationType.SIMPLE,
                enabled=True,
            ),
        )

        data = PredefinedData(models=(), voices=(), voice_normalizations=normalizations)

        assert data.voice_normalizations == normalizations
        assert isinstance(data.voice_normalizations, tuple)

    def test_predefined_data_is_frozen(self):
        """PredefinedData dataclass is immutable (frozen)."""
        data = PredefinedData(models=(), voices=())
        with pytest.raises(FrozenInstanceError):
            data.models = ()


CLOSED_VALUE_OBJECTS = [
    pytest.param(
        ModelInfo(id="v5_6_ru", engine_type=EngineType.SILERO, upstream_id="v5_6_ru"),
        id="ModelInfo",
    ),
    pytest.param(
        Voice(id="v5_6_ru-aidar", name="aidar", speaker="aidar", model_id="v5_6_ru"),
        id="Voice",
    ),
    pytest.param(
        VoiceNormalization(
            voice_id="v5_6_ru-aidar",
            text_format=TextFormat.TEXT,
            language="ru",
            type=NormalizationType.SIMPLE,
            enabled=True,
        ),
        id="VoiceNormalization",
    ),
    pytest.param(Prompt(id="ru_text", text="Normalize digits", model="qwen3.5:4b"), id="Prompt"),
    pytest.param(PredefinedData(models=(), voices=()), id="PredefinedData"),
]


@pytest.mark.parametrize("value_object", CLOSED_VALUE_OBJECTS)
class TestClosedValueObjects:
    """A DataStorage value object cannot gain attributes after construction."""

    def test_every_field_refuses_reassignment(self, value_object):
        """Every declared field is frozen, not just one chosen per class above."""
        for field in fields(value_object):
            with pytest.raises(FrozenInstanceError):
                setattr(value_object, field.name, getattr(value_object, field.name))

    def test_has_no_attribute_dictionary(self, value_object):
        """A closed value object has no __dict__ to write new attributes into."""
        assert not hasattr(value_object, "__dict__")

    def test_refuses_a_new_attribute_even_via_object_setattr(self, value_object):
        """Bypassing the frozen guard still cannot add an attribute to a closed object."""
        with pytest.raises(AttributeError):
            object.__setattr__(value_object, "extra_attribute", "value")


class TestTTSResult:
    def test_tts_result_has_all_fields(self):
        """TTSResult dataclass has audio (np.ndarray), sample_rate, bytes_per_sample, channels."""
        audio = np.array([0, 1, 2, 3], dtype=np.int16)
        result = TtsResult(audio=audio, sample_rate=48000, bytes_per_sample=2, channels=1)
        assert isinstance(result.audio, np.ndarray)
        assert np.array_equal(result.audio, audio)
        assert result.sample_rate == 48000
        assert result.bytes_per_sample == 2
        assert result.channels == 1


class TestContiguousAudio:
    """A Chunk's audio can be addressed as raw bytes, without a copy on the way."""

    def test_strided_audio_becomes_contiguous(self):
        """Audio with gaps between its samples reaches the caller as one run of samples."""
        strided = np.zeros(8, dtype=np.int16)[::2]
        assert not strided.flags["C_CONTIGUOUS"]

        result = TtsResult(audio=strided, sample_rate=48000, bytes_per_sample=2, channels=1)

        assert result.audio.flags["C_CONTIGUOUS"]
        assert np.array_equal(result.audio, strided)

    def test_contiguous_audio_is_not_copied(self):
        """Audio already contiguous is handed straight over, so no copy is paid for."""
        audio = np.zeros(8, dtype=np.int16)

        result = TtsResult(audio=audio, sample_rate=48000, bytes_per_sample=2, channels=1)

        assert result.audio is audio


class TestSampleAxis:
    """Audio needs a sample axis, because the TTS Engine Hub frames audio by slicing one."""

    def test_audio_without_a_sample_axis_is_rejected(self):
        """Audio carrying a single sample and no sample axis is refused where it arrives."""
        with pytest.raises(ValueError, match="sample"):
            TtsResult(
                audio=np.zeros((), dtype=np.int16),
                sample_rate=48000,
                bytes_per_sample=2,
                channels=1,
            )

    def test_empty_audio_is_accepted(self):
        """Audio with no samples at all is silence, which a Chunk is allowed to carry."""
        result = TtsResult(
            audio=np.zeros(0, dtype=np.int16), sample_rate=48000, bytes_per_sample=2, channels=1
        )

        assert result.audio.shape == (0,)


class TestEngineTypeRepoUrls:
    """Every TTS Engine family says where it comes from."""

    def test_every_family_carries_the_url_of_its_project(self):
        """A family declared without a URL could only ever be advertised uncredited."""
        assert set(ENGINE_REPO_URLS) == set(EngineType)

    @pytest.mark.parametrize(
        ("engine_type", "expected_url"),
        [
            (EngineType.SILERO, "https://github.com/snakers4/silero-models"),
            (EngineType.QWEN3, "https://github.com/QwenLM/Qwen3-TTS"),
            (EngineType.PROXY, "https://platform.openai.com/docs/guides/text-to-speech"),
        ],
    )
    def test_a_family_points_at_its_own_project(self, engine_type, expected_url):
        """Pins what each URL *is*, not merely that one was written down.

        Without this the tests comparing a credit against `ENGINE_REPO_URLS` prove only
        that the handler reads the mapping: swapping one family's URL for another's
        would leave them green, and every client would follow the wrong link.
        """
        assert ENGINE_REPO_URLS[engine_type] == expected_url
