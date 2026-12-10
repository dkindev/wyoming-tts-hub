"""A Proxy Model Info delegates synthesis to a provider through the OpenAI backend.

The seams here are the public ones: the config-to-domain conversion, the Engine
Factory that resolves the named key, and the provider client boundary the OpenAI
TTS Engine speaks to.
"""

import struct
import unittest.mock

import httpx
import pytest
from openai import APIError

from src.config import Settings
from src.predefined_data import PredefinedConfigDataBuilder
from src.tts.data_storage import InMemoryDataStorage
from src.tts.engine_factory import TtsEngineFactory
from src.tts.models import BackendType, EngineType, ModelInfo, ProxyConfig, TextFormat
from src.tts.openai_engine import OpenAiTtsEngine
from tests.helpers import make_model_info, make_voice

BASE_URL = "https://api.openai.com/v1"
KEY_VARIABLE = "TTS_HUB_PROXY_KEY"
MODEL_ID = "openai_hd"
UPSTREAM_ID = "tts-1-hd"

PROXY_MODEL = f"""
models:
  {MODEL_ID}:
    engine_type: proxy
    backend_type: openai
    languages: [en]
    ssml_supported: false
    upstream_id: {UPSTREAM_ID}
    proxy_config:
      base_url: {BASE_URL}
      api_key_env: {KEY_VARIABLE}
    voices:
      - name: alloy
        speaker: alloy
"""


def settings_from_yaml(tmp_path, monkeypatch, body: str) -> Settings:
    """Read exactly this YAML, with no other source winning."""
    path = tmp_path / "config.yml"
    path.write_text(body)
    monkeypatch.setenv("TTS_CONFIG_PATH", str(path))
    return Settings()


class TestProxyConfigReachesTheDomain:
    def test_a_proxy_models_config_is_carried_into_the_model_info(self, tmp_path, monkeypatch):
        """The base URL and named key variable survive configuration and storage."""
        monkeypatch.setenv(KEY_VARIABLE, "sk-provider-key")
        settings = settings_from_yaml(tmp_path, monkeypatch, PROXY_MODEL)
        storage = InMemoryDataStorage(PredefinedConfigDataBuilder(settings).build())

        model_info = storage.get_model_info(MODEL_ID)
        assert model_info is not None
        assert model_info.engine_type is EngineType.PROXY
        assert model_info.backend_type is BackendType.OPENAI
        assert model_info.upstream_id == UPSTREAM_ID
        assert model_info.proxy_config == ProxyConfig(base_url=BASE_URL, api_key_env=KEY_VARIABLE)

    def test_a_proxy_config_names_the_key_variable_as_mandatory(self, tmp_path, monkeypatch):
        """A proxy config that names no variable is refused, naming the model and field."""
        body = PROXY_MODEL.replace(f"      api_key_env: {KEY_VARIABLE}\n", "")

        with pytest.raises(ValueError) as exc_info:
            settings_from_yaml(tmp_path, monkeypatch, body)

        message = str(exc_info.value)
        assert MODEL_ID in message
        assert "api_key_env" in message


def proxy_model_info(**overrides) -> ModelInfo:
    """A Proxy Model Info on the OpenAI backend, with the given overrides."""
    values = {
        "id": MODEL_ID,
        "engine_type": EngineType.PROXY,
        "backend_type": BackendType.OPENAI,
        "upstream_id": UPSTREAM_ID,
        "proxy_config": ProxyConfig(base_url=BASE_URL, api_key_env=KEY_VARIABLE),
    }
    values.update(overrides)
    return make_model_info(**values)


class TestFactoryResolvesTheNamedKey:
    def test_a_proxy_model_on_openai_builds_an_openai_engine(self, monkeypatch):
        """The family/backend pair declared by a Proxy Model Info selects its engine."""
        monkeypatch.setenv(KEY_VARIABLE, "sk-provider-key")

        engine = TtsEngineFactory(settings=Settings(_env_file=None)).create(proxy_model_info())

        assert isinstance(engine, OpenAiTtsEngine)
        assert engine.model_info.id == MODEL_ID

    def test_an_unset_key_variable_fails_naming_the_model_and_the_variable(self, monkeypatch):
        """Construction fails at the factory, pointing at the entry to fix."""
        monkeypatch.delenv(KEY_VARIABLE, raising=False)

        with pytest.raises(ValueError) as exc_info:
            TtsEngineFactory(settings=Settings(_env_file=None)).create(proxy_model_info())

        message = str(exc_info.value)
        assert MODEL_ID in message
        assert KEY_VARIABLE in message

    def test_an_empty_key_variable_fails_naming_the_model_and_the_variable(self, monkeypatch):
        """An empty value is no key at all, not a usable credential."""
        monkeypatch.setenv(KEY_VARIABLE, "  ")

        with pytest.raises(ValueError) as exc_info:
            TtsEngineFactory(settings=Settings(_env_file=None)).create(proxy_model_info())

        message = str(exc_info.value)
        assert MODEL_ID in message
        assert KEY_VARIABLE in message

    def test_no_dotenv_or_standard_name_supplies_a_missing_key(self, tmp_path, monkeypatch):
        """Only the process environment variable the model names counts."""
        (tmp_path / ".env").write_text(f"{KEY_VARIABLE}=sk-from-dotenv\n")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-standard-name")
        monkeypatch.delenv(KEY_VARIABLE, raising=False)

        with pytest.raises(ValueError) as exc_info:
            TtsEngineFactory(settings=Settings(_env_file=None)).create(proxy_model_info())

        assert KEY_VARIABLE in str(exc_info.value)

    def test_a_proxy_model_without_a_proxy_config_is_refused_by_name(self, monkeypatch):
        """The OpenAI backend cannot build an engine with no service to connect to."""
        monkeypatch.setenv(KEY_VARIABLE, "sk-provider-key")

        with pytest.raises(ValueError) as exc_info:
            TtsEngineFactory(settings=Settings(_env_file=None)).create(
                proxy_model_info(proxy_config=None)
            )

        assert MODEL_ID in str(exc_info.value)


async def byte_chunks(*chunks: bytes):
    """Yield provider response bytes one at a time, as the audio API streams them."""
    for chunk in chunks:
        yield chunk


class StreamingResponse:
    """The provider's binary response, whose bytes are read through `iter_bytes()`."""

    def __init__(self, *chunks: bytes):
        self.iter_bytes = unittest.mock.MagicMock(return_value=byte_chunks(*chunks))


class ResponseContext:
    """The async context manager returned by `with_streaming_response.create()`."""

    def __init__(self, *chunks: bytes):
        self.response = StreamingResponse(*chunks)

    async def __aenter__(self) -> StreamingResponse:
        return self.response

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None


def provider_stream(client, *chunks: bytes) -> ResponseContext:
    """Make the provider client stream the given chunks through its response context."""
    context = ResponseContext(*chunks)
    client.audio.speech.with_streaming_response.create.return_value = context
    return context


@pytest.fixture
def provider():
    """A mocked provider client and the constructor handed to the engine."""
    client = unittest.mock.MagicMock()
    client.audio.speech.with_streaming_response.create = unittest.mock.MagicMock()
    client.close = unittest.mock.AsyncMock()
    constructor = unittest.mock.MagicMock(return_value=client)
    return client, constructor


class ProviderConnection:
    """A provider client whose connection state can be observed after teardown.

    Each connection streams a different sample, so the client that served a later
    synthesis is identified by the audio it produced, not by a recorded call count.
    """

    def __init__(self, sample: bytes):
        self.closed = False
        self.audio = unittest.mock.MagicMock()
        provider_stream(self, sample)

    async def close(self) -> None:
        if self.closed:
            raise AssertionError("provider connection released twice")
        self.closed = True


@pytest.fixture
def provider_connections():
    """Provider connections that report their state, and the constructor that builds them."""
    clients: list[ProviderConnection] = []

    def constructor(*, base_url, api_key):
        client = ProviderConnection(struct.pack("<h", 7 + 2 * len(clients)))
        clients.append(client)
        return client

    return clients, constructor


def build_engine(monkeypatch, constructor) -> OpenAiTtsEngine:
    """Build the factory-resolved engine through the injected provider client seam."""
    monkeypatch.setenv(KEY_VARIABLE, "sk-provider-key")
    return TtsEngineFactory(
        settings=Settings(_env_file=None),
        openai_client_factory=constructor,
    ).create(proxy_model_info())


def proxy_voice(*, instruct: str | None = None):
    """The Voice a Proxy Model Info speaks with, mapping to the provider's `alloy`."""
    return make_voice(
        voice_id=f"{MODEL_ID}-alloy",
        name="Local Alloy",
        speaker="alloy",
        model=MODEL_ID,
        instruct=instruct,
    )


@pytest.mark.asyncio
class TestClientConstructorSeam:
    async def test_the_engine_builds_its_client_from_an_injected_constructor(self, provider):
        """The engine's public constructor accepts the provider client seam."""
        client, constructor = provider
        engine = OpenAiTtsEngine(
            model_info=proxy_model_info(),
            base_url=BASE_URL,
            api_key="sk-provider-key",
            client_factory=constructor,
        )

        await engine.warmup()

        constructor.assert_called_once_with(base_url=BASE_URL, api_key="sk-provider-key")
        client.audio.speech.with_streaming_response.create.assert_not_called()

    async def test_an_engine_without_an_injected_constructor_still_warms_up(self, monkeypatch):
        """Omitting the seam leaves a usable provider client in place."""
        monkeypatch.setenv(KEY_VARIABLE, "sk-provider-key")
        engine = TtsEngineFactory(settings=Settings(_env_file=None)).create(proxy_model_info())

        await engine.warmup()
        await engine.close()


@pytest.mark.asyncio
class TestProviderBoundary:
    async def test_warmup_builds_the_client_without_a_request(self, monkeypatch, provider):
        """The client is ready before synthesis, but warming makes no provider call."""
        client, constructor = provider
        engine = build_engine(monkeypatch, constructor)

        await engine.warmup()

        constructor.assert_called_once_with(base_url=BASE_URL, api_key="sk-provider-key")
        client.audio.speech.with_streaming_response.create.assert_not_called()

    async def test_synthesis_maps_the_model_voice_sentence_and_pcm_format(
        self, monkeypatch, provider
    ):
        """Every sentence is sent to the provider with the local Voice's mapping."""
        client, constructor = provider
        provider_stream(client)
        engine = build_engine(monkeypatch, constructor)
        voice = proxy_voice(instruct="Speak slowly and calmly.")

        [result async for result in engine.synthesize_pcm("Hello there.", voice, TextFormat.TEXT)]

        request = client.audio.speech.with_streaming_response.create.call_args.kwargs
        assert request["model"] == UPSTREAM_ID
        assert request["voice"] == "alloy"
        assert request["input"] == "Hello there."
        assert request["response_format"] == "pcm"
        assert request["instructions"] == "Speak slowly and calmly."

    async def test_a_voice_without_an_instruction_sends_no_instructions(
        self, monkeypatch, provider
    ):
        """An absent or blank instruct is not forwarded as an empty instruction."""
        client, constructor = provider
        provider_stream(client)
        engine = build_engine(monkeypatch, constructor)

        [result async for result in engine.synthesize_pcm("Hi.", proxy_voice(), TextFormat.TEXT)]

        assert (
            "instructions"
            not in client.audio.speech.with_streaming_response.create.call_args.kwargs
        )

    async def test_streamed_audio_is_reported_as_24k_16bit_mono(self, monkeypatch, provider):
        """The provider's PCM is handed to the Hub with the format it actually has."""
        client, constructor = provider
        samples = struct.pack("<5h", 10, -20, 30, -40, 50)
        provider_stream(client, samples[:4], samples[4:])
        engine = build_engine(monkeypatch, constructor)

        results = [
            result async for result in engine.synthesize_pcm("Hi.", proxy_voice(), TextFormat.TEXT)
        ]

        assert len(results) == 2
        assert all(
            (result.sample_rate, result.bytes_per_sample, result.channels) == (24000, 2, 1)
            for result in results
        )
        assert b"".join(result.audio.tobytes() for result in results) == samples

    async def test_an_empty_provider_delivery_yields_no_result_and_keeps_the_samples(
        self, monkeypatch, provider
    ):
        """An empty delivery is not a Chunk, and does not disturb the samples around it."""
        client, constructor = provider
        samples = struct.pack("<3h", 11, -22, 33)
        provider_stream(client, samples[:3], b"", samples[3:])
        engine = build_engine(monkeypatch, constructor)

        results = [
            result async for result in engine.synthesize_pcm("Hi.", proxy_voice(), TextFormat.TEXT)
        ]

        assert [len(result.audio) for result in results] == [1, 2]
        assert b"".join(result.audio.tobytes() for result in results) == samples

    async def test_an_odd_byte_is_carried_into_the_next_chunk(self, monkeypatch, provider):
        """A chunk boundary may fall inside a sample; the two halves still make one."""
        client, constructor = provider
        samples = struct.pack("<3h", 100, 200, 300)
        provider_stream(client, samples[:3], samples[3:])
        engine = build_engine(monkeypatch, constructor)

        results = [
            result async for result in engine.synthesize_pcm("Hi.", proxy_voice(), TextFormat.TEXT)
        ]

        assert [len(result.audio) for result in results] == [1, 2]
        assert b"".join(result.audio.tobytes() for result in results) == samples

    async def test_a_trailing_odd_byte_is_never_half_a_sample(self, monkeypatch, provider):
        """A stray byte at the end of a stream is dropped, not emitted as a sample."""
        client, constructor = provider
        sample = struct.pack("<h", 42)
        provider_stream(client, sample + b"\x7f")
        engine = build_engine(monkeypatch, constructor)

        results = [
            result async for result in engine.synthesize_pcm("Hi.", proxy_voice(), TextFormat.TEXT)
        ]

        assert b"".join(result.audio.tobytes() for result in results) == sample

    async def test_closing_twice_releases_the_provider_connection_once(
        self, monkeypatch, provider_connections
    ):
        """A second close is harmless and never releases the same connection again."""
        clients, constructor = provider_connections
        engine = build_engine(monkeypatch, constructor)
        await engine.warmup()

        await engine.close()
        await engine.close()

        assert clients[0].closed

    async def test_a_closed_engine_builds_a_fresh_connection_on_next_use(
        self, monkeypatch, provider_connections
    ):
        """Teardown leaves the engine cold, so the next request uses a new client."""
        clients, constructor = provider_connections
        engine = build_engine(monkeypatch, constructor)

        await engine.warmup()
        await engine.close()
        results = [
            result async for result in engine.synthesize_pcm("Hi.", proxy_voice(), TextFormat.TEXT)
        ]

        assert len(clients) == 2
        assert clients[0].closed is True
        assert clients[1].closed is False
        assert b"".join(result.audio.tobytes() for result in results) == struct.pack("<h", 9)

    async def test_a_provider_api_error_reports_its_message_and_the_local_model_info(
        self, monkeypatch, provider
    ):
        """An upstream API error keeps the provider service's message, attributed locally."""
        client, constructor = provider
        provider_message = "provider rejected the request: quota exceeded"
        client.audio.speech.with_streaming_response.create.side_effect = APIError(
            provider_message,
            request=httpx.Request("POST", f"{BASE_URL}/audio/speech"),
            body=None,
        )
        engine = build_engine(monkeypatch, constructor)

        with pytest.raises(RuntimeError) as exc_info:
            [
                result
                async for result in engine.synthesize_pcm("Hi.", proxy_voice(), TextFormat.TEXT)
            ]

        message = str(exc_info.value)
        assert provider_message in message
        assert MODEL_ID in message

    async def test_a_stream_failure_reports_the_local_model_info_without_provider_detail(
        self, monkeypatch, provider
    ):
        """A failure part-way through the stream names the Model Info, without upstream detail."""
        client, constructor = provider
        stream_message = "connection dropped mid-stream"

        async def failing_stream():
            yield struct.pack("<h", 1)
            raise RuntimeError(stream_message)

        context = provider_stream(client)
        context.response.iter_bytes.return_value = failing_stream()
        engine = build_engine(monkeypatch, constructor)

        results = []
        with pytest.raises(RuntimeError) as exc_info:
            async for result in engine.synthesize_pcm("Hi.", proxy_voice(), TextFormat.TEXT):
                results.append(result)

        assert len(results) == 1
        message = str(exc_info.value)
        assert MODEL_ID in message
        assert stream_message not in message
