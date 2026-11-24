from src.tts.data_storage import DataStorage, InMemoryDataStorage
from src.tts.models import (
    NormalizationType,
    PredefinedData,
    Prompt,
    TextFormat,
    Voice,
    VoiceNormalization,
)
from tests.helpers import FakeDataStorage, make_model_info, make_voice


def make_data() -> PredefinedData:
    """Two Model Infos, their Voices, and one normalization override."""
    return PredefinedData(
        models=(make_model_info(warmup=True), make_model_info(id="v3_en")),
        voices=(
            Voice(id="v5_6_ru-aidar", name="aidar", speaker="aidar", model_id="v5_6_ru"),
            Voice(id="v3_en-en_0", name="en_0", speaker="en_0", model_id="v3_en"),
        ),
        voice_normalizations=(
            VoiceNormalization(
                voice_id="v5_6_ru-aidar",
                text_format=TextFormat.TEXT,
                language="ru",
                type=NormalizationType.SIMPLE,
                enabled=True,
            ),
        ),
    )


def assert_tuple_snapshots(storage: DataStorage) -> None:
    """Every collection read hands out an immutable snapshot."""
    for collection in (
        storage.get_voices(),
        storage.get_model_infos(),
        storage.get_voice_normalizations(),
        storage.get_prompts(),
    ):
        assert isinstance(collection, tuple)


class TestInMemoryDataStorage:
    """Every lookup is answered from the supplied PredefinedData, without a file."""

    def test_indexes_models_and_voices_from_supplied_data(self):
        storage = InMemoryDataStorage(make_data())

        assert {m.id for m in storage.get_model_infos()} == {"v5_6_ru", "v3_en"}
        assert storage.get_model_info("v5_6_ru") is not None
        assert storage.get_model_info("ghost") is None

        assert {v.id for v in storage.get_voices()} == {"v5_6_ru-aidar", "v3_en-en_0"}
        assert storage.get_voice("v5_6_ru-aidar").model_id == "v5_6_ru"
        assert storage.get_voice("ghost") is None

    def test_get_voices_returns_a_tuple_of_voices(self):
        storage = InMemoryDataStorage(make_data())

        voices = storage.get_voices()
        assert isinstance(voices, tuple)
        assert {voice.name for voice in voices} == {"aidar", "en_0"}

    def test_every_collection_read_hands_out_a_tuple(self):
        assert_tuple_snapshots(InMemoryDataStorage(make_data()))

    def test_empty_data_answers_no_voices_or_models(self):
        storage = InMemoryDataStorage(PredefinedData(models=(), voices=()))

        assert storage.get_voices() == ()
        assert storage.get_model_infos() == ()

    def test_keeps_the_warmup_flags_the_supplied_data_carries(self):
        data = PredefinedData(
            models=(make_model_info(id="eager", warmup=True), make_model_info(id="cold")),
            voices=(
                make_voice(voice_id="eager-aidar", name="aidar", model="eager", warmup=True),
                make_voice(voice_id="cold-baya", name="baya", model="cold"),
            ),
        )

        storage = InMemoryDataStorage(data)

        assert storage.get_model_info("eager").warmup is True
        assert storage.get_model_info("cold").warmup is False
        assert storage.get_voice("eager-aidar").warmup is True
        assert storage.get_voice("cold-baya").warmup is False

    def test_indexes_voice_normalizations_from_supplied_data(self):
        storage = InMemoryDataStorage(make_data())

        normalization = storage.get_voice_normalization("v5_6_ru-aidar", TextFormat.TEXT, "ru")
        assert normalization is not None
        assert normalization.type is NormalizationType.SIMPLE
        assert storage.get_voice_normalization("v5_6_ru-aidar", TextFormat.SSML, "ru") is None
        assert storage.get_voice_normalization("v5_6_ru-aidar", TextFormat.TEXT, "en") is None
        assert storage.get_voice_normalization("ghost", TextFormat.TEXT, "ru") is None
        assert storage.get_voice_normalizations() == (normalization,)

    def test_absent_normalizations_index_as_empty(self):
        storage = InMemoryDataStorage(PredefinedData(models=(), voices=()))

        assert storage.get_voice_normalization("ghost", TextFormat.TEXT, "ru") is None
        assert storage.get_voice_normalizations() == ()

    def test_indexes_prompts_from_supplied_data(self):
        prompts = (
            Prompt(id="ru_text", text="Normalize digits", model="qwen3.5:4b"),
            Prompt(id="en_text", text="Expand abbreviations", model="gpt-4o"),
        )
        storage = InMemoryDataStorage(PredefinedData(models=(), voices=(), prompts=prompts))

        assert storage.get_prompt("ru_text") == prompts[0]
        assert storage.get_prompt("en_text") == prompts[1]
        assert storage.get_prompt("ghost") is None
        assert storage.get_prompts() == prompts

    def test_absent_prompts_index_as_empty(self):
        storage = InMemoryDataStorage(PredefinedData(models=(), voices=()))

        assert storage.get_prompt("ghost") is None
        assert storage.get_prompts() == ()


class TestFakeDataStorage:
    """The test double answers the same Prompt queries as the real storage."""

    def test_every_collection_read_hands_out_a_tuple(self):
        data = make_data()
        assert_tuple_snapshots(
            FakeDataStorage(
                models=data.models,
                voices=data.voices,
                voice_normalizations=data.voice_normalizations,
                prompts=(Prompt(id="ru_text", text="Normalize digits", model="qwen3.5:4b"),),
            )
        )

    def test_answers_by_id_and_list_queries_for_prompts(self):
        prompts = (Prompt(id="ru_text", text="Normalize digits", model="qwen3.5:4b"),)
        storage = FakeDataStorage(prompts=prompts)

        assert storage.get_prompt("ru_text") == prompts[0]
        assert storage.get_prompt("ghost") is None
        assert storage.get_prompts() == prompts

    def test_answers_no_prompts_when_none_are_given(self):
        storage = FakeDataStorage()

        assert storage.get_prompt("ghost") is None
        assert storage.get_prompts() == ()

    def test_a_disabled_normalization_is_still_indexed(self):
        data = PredefinedData(
            models=(),
            voices=(),
            voice_normalizations=(
                VoiceNormalization(
                    voice_id="v5_6_ru-aidar",
                    text_format=TextFormat.TEXT,
                    language="ru",
                    type=NormalizationType.SIMPLE,
                    enabled=False,
                ),
            ),
        )

        storage = InMemoryDataStorage(data)

        normalization = storage.get_voice_normalization("v5_6_ru-aidar", TextFormat.TEXT, "ru")
        assert normalization is not None
        assert normalization.enabled is False
