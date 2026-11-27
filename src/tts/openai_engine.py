from collections.abc import AsyncIterator, Callable

import numpy as np
from openai import APIError, AsyncOpenAI

from src.tts.engine import TtsEngine
from src.tts.models import ModelInfo, TextFormat, TtsResult, Voice, resolve_upstream_id

SAMPLE_RATE = 24000
"""The provider's speech endpoint returns 24 kHz PCM, whatever the local models use."""

RESPONSE_FORMAT = "pcm"
"""Ask for raw PCM rather than a container, so audio can be framed as it arrives."""


class OpenAiTtsEngine(TtsEngine):
    """A TTS Engine that delegates each Sentence to an OpenAI-compatible audio API."""

    def __init__(
        self,
        model_info: ModelInfo,
        base_url: str,
        api_key: str,
        client_factory: Callable[..., AsyncOpenAI] | None = None,
    ):
        super().__init__(model_info)
        self._base_url = base_url
        self._api_key = api_key
        self._client_factory = client_factory if client_factory is not None else AsyncOpenAI
        self._client: AsyncOpenAI | None = None

    async def _warmup(self, voices: list[Voice] | None = None) -> bool:
        # Building an SDK client is local work: it validates the URL and stores the key,
        # and makes no request, so a cold model is ready before the first Sentence.
        # The constructor is injectable so the provider boundary is testable without
        # patching the SDK module the engine happens to import it from.
        self._client = self._client_factory(base_url=self._base_url, api_key=self._api_key)
        return True

    async def _cleanup(self) -> None:
        # The SDK client owns an async connection, so it is released through the base
        # class's client hook rather than its synchronous resource hook.
        client, self._client = self._client, None
        if client is not None:
            await client.close()

        await super()._cleanup()

    async def _synthesize_pcm(
        self,
        text: str,
        voice: Voice,
        text_format: TextFormat,
        language: str | None = None,
    ) -> AsyncIterator[TtsResult]:
        """Synthesize one Sentence and stream its PCM to the Hub.

        A Proxy Model Info declares no SSML support, so a request that reaches this
        Engine is plain text; `text_format` and `language` are not part of the provider's
        speech request.
        """
        client = self._client
        assert client is not None

        request: dict[str, str] = {
            "model": resolve_upstream_id(self._model_info),
            "voice": voice.speaker,
            "input": text,
            "response_format": RESPONSE_FORMAT,
        }
        instruction = (voice.instruct or "").strip()
        if instruction:
            request["instructions"] = instruction

        carry = bytearray()

        try:
            async with client.audio.speech.with_streaming_response.create(**request) as response:
                async for chunk in response.iter_bytes():
                    if not chunk:
                        continue

                    carry.extend(chunk)

                    # Calculate the boundary as a multiple of 2 bytes (int16)
                    aligned_len = len(carry) - (len(carry) % 2)

                    if aligned_len > 0:
                        # Extract the aligned data and keep the remainder (0 or 1 byte)
                        data = bytes(carry[:aligned_len])
                        del carry[:aligned_len]

                        yield TtsResult(
                            audio=np.frombuffer(data, dtype="<i2").copy(),
                            sample_rate=SAMPLE_RATE,
                            bytes_per_sample=2,
                            channels=1,
                        )
        except APIError as e:
            raise RuntimeError(
                f"OpenAI API error for model '{self._model_info.id}': {e.message}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Unexpected error streaming audio for model '{self._model_info.id}'"
            ) from e
