from abc import ABC, abstractmethod

from src.tts.models import ModelInfo, PredefinedData, TextFormat, Voice, VoiceNormalization


class DataStorage(ABC):
    @abstractmethod
    def get_voices(self) -> list[Voice]:
        ...

    @abstractmethod
    def get_voice(self, voice_id: str) -> Voice | None:
        ...

    @abstractmethod
    def get_model_info(self, model_id: str) -> ModelInfo | None:
        ...

    @abstractmethod
    def get_model_infos(self) -> list[ModelInfo]:
        ...

    @abstractmethod
    def get_voice_normalization(
        self, voice_id: str, text_format: TextFormat, language: str
    ) -> VoiceNormalization | None:
        ...

    @abstractmethod
    def get_voice_normalizations(self) -> list[VoiceNormalization]:
        ...


class InMemoryDataStorage(DataStorage):
    """Indexes a supplied PredefinedData and answers every lookup from it."""

    def __init__(self, data: PredefinedData):
        self._models: dict[str, ModelInfo] = {
            model_info.id: model_info for model_info in data.models
        }
        self._voices_by_id: dict[str, Voice] = {voice.id: voice for voice in data.voices}
        self._voice_normalizations: dict[str, VoiceNormalization] = {
            f"{vn.voice_id}__{vn.text_format.value}__{vn.language}": vn
            for vn in (data.voice_normalizations or [])
        }

    def get_voices(self) -> list[Voice]:
        return list(self._voices_by_id.values())

    def get_voice(self, voice_id: str) -> Voice | None:
        return self._voices_by_id.get(voice_id)

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        return self._models.get(model_id)

    def get_model_infos(self) -> list[ModelInfo]:
        return list(self._models.values())

    def get_voice_normalization(
        self, voice_id: str, text_format: TextFormat, language: str
    ) -> VoiceNormalization | None:
        return self._voice_normalizations.get(f"{voice_id}__{text_format.value}__{language}")

    def get_voice_normalizations(self) -> list[VoiceNormalization]:
        return list(self._voice_normalizations.values())
