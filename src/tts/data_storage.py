from abc import ABC, abstractmethod

from src.tts.models import ModelInfo, PredefinedData, Prompt, TextFormat, Voice, VoiceNormalization


class DataStorage(ABC):
    @abstractmethod
    def get_voices(self) -> tuple[Voice, ...]:
        ...

    @abstractmethod
    def get_voice(self, voice_id: str) -> Voice | None:
        ...

    @abstractmethod
    def get_model_info(self, model_id: str) -> ModelInfo | None:
        ...

    @abstractmethod
    def get_model_infos(self) -> tuple[ModelInfo, ...]:
        ...

    @abstractmethod
    def get_voice_normalization(
        self, voice_id: str, text_format: TextFormat, language: str
    ) -> VoiceNormalization | None:
        ...

    @abstractmethod
    def get_voice_normalizations(self) -> tuple[VoiceNormalization, ...]:
        ...

    @abstractmethod
    def get_prompt(self, prompt_id: str) -> Prompt | None:
        ...

    @abstractmethod
    def get_prompts(self) -> tuple[Prompt, ...]:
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
            for vn in (data.voice_normalizations or ())
        }
        self._prompts: dict[str, Prompt] = {prompt.id: prompt for prompt in (data.prompts or ())}

    def get_voices(self) -> tuple[Voice, ...]:
        return tuple(self._voices_by_id.values())

    def get_voice(self, voice_id: str) -> Voice | None:
        return self._voices_by_id.get(voice_id)

    def get_model_info(self, model_id: str) -> ModelInfo | None:
        return self._models.get(model_id)

    def get_model_infos(self) -> tuple[ModelInfo, ...]:
        return tuple(self._models.values())

    def get_voice_normalization(
        self, voice_id: str, text_format: TextFormat, language: str
    ) -> VoiceNormalization | None:
        return self._voice_normalizations.get(f"{voice_id}__{text_format.value}__{language}")

    def get_voice_normalizations(self) -> tuple[VoiceNormalization, ...]:
        return tuple(self._voice_normalizations.values())

    def get_prompt(self, prompt_id: str) -> Prompt | None:
        return self._prompts.get(prompt_id)

    def get_prompts(self) -> tuple[Prompt, ...]:
        return tuple(self._prompts.values())
