from collections.abc import Callable

from loguru import logger
from openai import AsyncOpenAI

from src.config import (
    NormalizationSettings,
    TextFormatNormalizationSettings,
)
from src.tts.data_storage import DataStorage
from src.tts.models import (
    Prompt,
    TextFormat,
    Voice,
    VoiceNormalization,
)
from src.tts.preprocessing import (
    OpenAiTextNormalizer,
    PlainTextNormalizer,
    SsmlNormalizer,
    TextNormalizer,
)


class TextNormalizerFactory:
    def __init__(
        self,
        openai_client: AsyncOpenAI,
        settings: NormalizationSettings,
        storage: DataStorage,
    ):
        self._settings = settings
        self._storage = storage
        self._openai_client = openai_client

        def _create_openai_normalizer(
            voice: Voice,
            voice_normalization: VoiceNormalization | None,
            settings: TextFormatNormalizationSettings,
            language: str,
        ) -> TextNormalizer | None:
            """Build a normalizer from the Voice's Prompt, or the Language's one.

            Both ids are resolved against the storage: the Voice's takes precedence,
            and the server-wide one is used when the Voice names no Prompt. When
            neither id names a Prompt the storage holds, the request gets no
            normalizer rather than an error.
            """
            if self._openai_client is None:
                return None

            prompt: Prompt | None = (
                self._storage.get_prompt(voice_normalization.prompt_id)
                if voice_normalization is not None and voice_normalization.prompt_id
                else None
            ) or self._prompt_for_language(settings=settings, language=language)

            if prompt is None:
                return None

            return OpenAiTextNormalizer(
                client=self._openai_client, model=prompt.model, promt=prompt.text
            )

        self._builders: dict[
            str,
            Callable[
                [Voice, VoiceNormalization | None, TextFormatNormalizationSettings, str],
                TextNormalizer | None,
            ],
        ] = {
            # key: "{text_format}__{normalization_type}"
            "text__simple": lambda v, vn, s, language: PlainTextNormalizer(),
            "ssml__simple": lambda v, vn, s, language: SsmlNormalizer(),
            "text__openai": _create_openai_normalizer,
            "ssml__openai": _create_openai_normalizer,
        }

    def _prompt_for_language(
        self, settings: TextFormatNormalizationSettings, language: str
    ) -> Prompt | None:
        """Return the Prompt the server-wide settings name for a Language, if any.

        Resolution is two steps: the Language-level setting names a prompt id, and
        the storage holds the Prompt that id stands for. The Language is matched
        exactly — it is the only Language a request can resolve to, since it is the
        one a Model Info declared — so a key written any other way is unreachable,
        which the Predefined Data builder reports at startup. An id the storage
        does not hold resolves to no Prompt; startup refuses such a reference
        before any request is served.
        """
        if not settings.prompts:
            return None

        prompt_id = settings.prompts.get(language)
        if prompt_id is None:
            return None

        return self._storage.get_prompt(prompt_id)

    def create(self, voice: Voice, text_format: TextFormat, language: str) -> TextNormalizer | None:
        if voice is None:
            raise TypeError("voice cannot be None")

        if language is None:
            raise TypeError("language cannot be None")

        settings = self._settings.text if text_format is TextFormat.TEXT else self._settings.ssml

        voice_normalization = self._storage.get_voice_normalization(
            voice_id=voice.id, text_format=text_format, language=language
        )
        if voice_normalization is not None:
            if not voice_normalization.enabled:
                return None

            normalization_type = voice_normalization.type
        else:
            if not settings.enabled:
                return None

            normalization_type = settings.type

        builder = self._builders.get(f"{text_format.value}__{normalization_type.value}")
        if builder is None:
            logger.warning(
                "Text normalizer not found in factory. Language: {language}. "
                "Format: {format}. Type: {type}",
                language=language,
                format=text_format.value,
                type=normalization_type.value,
            )
            return None

        return builder(voice, voice_normalization, settings, language)
