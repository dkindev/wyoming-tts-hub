import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from loguru import logger

from src.tts.models import (
    ModelInfo,
    TextFormat,
    TtsResult,
    Voice,
)


class TtsEngine(ABC):
    def __init__(self, model_info: ModelInfo):
        self._model_info = model_info
        self._loaded = False
        self._closed = False
        self._lock = asyncio.Lock()

    @property
    def model_info(self) -> ModelInfo:
        """The ModelInfo this engine was built for."""
        return self._model_info

    async def synthesize_pcm(
        self, text: str, voice: Voice, text_format: TextFormat, language: str | None = None
    ) -> AsyncIterator[TtsResult]:
        text = text.strip()
        if not text:
            raise ValueError("Text is empty or whitespace")

        if not voice:
            raise ValueError("Voice cannot be none")

        if voice.model_id != self._model_info.id:
            raise ValueError(f"Unsupported voice: {voice.id}")

        if not self._loaded:
            await self.warmup(voices=[voice])

        async for item in self._synthesize_pcm(text, voice, text_format, language):
            yield item

    async def warmup(self, voices: list[Voice] | None = None) -> None:
        if self._loaded:
            return

        async with self._lock:
            if self._loaded:
                return

            logger.debug(
                "Warming up model '{model_id}'",
                model_id=self._model_info.id,
            )

            try:
                self._loaded = await self._warmup(voices)
                self._closed = False
                logger.debug("Model '{model}' has been warmed up.", model=self._model_info.id)
            except Exception as e:
                raise RuntimeError(f"Failed to warm up the model '{self._model_info.id}'") from e

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return

            self._closed = True

            try:
                await self._cleanup()
            finally:
                self._loaded = False

    async def _cleanup(self) -> None:
        """Release this TTS Engine's resources, if it holds any."""
        return

    @abstractmethod
    async def _warmup(self, voices: list[Voice] | None = None) -> bool:
        ...

    @abstractmethod
    def _synthesize_pcm(
        self,
        text: str,
        voice: Voice,
        text_format: TextFormat,
        language: str | None = None,
    ) -> AsyncIterator[TtsResult]:
        ...
