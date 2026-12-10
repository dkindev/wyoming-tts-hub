import asyncio
import signal
from functools import partial

from loguru import logger
from openai import AsyncOpenAI
from wyoming.server import AsyncServer, AsyncTcpServer

from src.config import (
    OpenAiSettings,
    TorchSettings,
    get_settings,
)
from src.handler import TtsEngineHubEventHandler
from src.logger import setup_logging
from src.predefined_data import PredefinedConfigDataBuilder
from src.tts.data_storage import InMemoryDataStorage
from src.tts.engine_factory import TtsEngineFactory
from src.tts.engine_hub import TtsEngineHub
from src.tts.engine_manager import TtsEngineManager
from src.tts.middleware import (
    FramingMiddleware,
    NormalizeTextMiddleware,
    ResolveLanguageMiddleware,
    SplitSentencesMiddleware,
)
from src.tts.models import BackendType
from src.tts.preprocessing import (
    TextNormalizerFactory,
    TextSentencizerFactory,
)


def setup_torch_backend(settings: TorchSettings):
    """Configure torch for an instance that serves torch-backed Model Infos.

    Called only when `Settings.requires_backend(BackendType.TORCH)` says an Enabled
    Model Info needs torch; callers pass `Settings.torch`. Torch is neither imported
    nor configured otherwise. A torch-enabled instance whose torch cannot be imported
    or configured fails startup rather than serving a partial catalogue.
    """
    import torch

    torch.set_num_threads(settings.num_threads)
    torch.set_num_interop_threads(settings.num_interop_threads)
    if settings.flush_denormal and hasattr(torch, "set_flush_denormal"):
        torch.set_flush_denormal(True)


def create_openai_client(settings: OpenAiSettings) -> AsyncOpenAI:
    if settings is None:
        return None

    if not settings.base_url or not settings.api_key:
        return None

    openai_client = AsyncOpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key,
    )

    return openai_client


async def register_zeroconf_server(name: str, for_server: AsyncServer):
    if not isinstance(for_server, AsyncTcpServer):
        raise ValueError("Zeroconf requires tcp:// uri")

    from wyoming.zeroconf import HomeAssistantZeroconf

    tcp_server: AsyncTcpServer = for_server
    hass_zeroconf = HomeAssistantZeroconf(
        name=name,
        port=tcp_server.port,
        host=tcp_server.host,
    )
    await hass_zeroconf.register_server()
    logger.debug("Zeroconf discovery enabled")


async def main():
    settings = get_settings()

    if settings.env_type == "development":
        logger.debug(settings)

    data_storage = InMemoryDataStorage(PredefinedConfigDataBuilder(settings).build())

    if settings.requires_backend(BackendType.TORCH):
        setup_torch_backend(settings.torch)

    server = AsyncServer.from_uri(settings.uri)

    normalization_client = create_openai_client(settings.normalization.openai)
    engine_manager = TtsEngineManager(
        cache_half_life_seconds=settings.cache_half_life,
        cache_capacity=settings.max_models,
        inference_timeout=settings.inference_timeout,
        max_concurrent_sentences_per_model=settings.max_concurrent_sentences_per_model,
        engine_factory=TtsEngineFactory(settings=settings),
        data_storage=data_storage,
        max_voice_prompts=settings.max_voice_prompts,
    )

    middlewares = [
        FramingMiddleware(frame_duration=settings.frame_duration).invoke,
        ResolveLanguageMiddleware().invoke,
        SplitSentencesMiddleware(
            max_sentence_chars=settings.max_sentence_chars,
            text_sentencizer_factory=TextSentencizerFactory(),
        ).invoke,
        NormalizeTextMiddleware(
            timeout=settings.normalization.timeout,
            max_concurrent_sentences=settings.normalization.max_concurrent_sentences_per_request,
            text_normalizer_factory=TextNormalizerFactory(
                openai_client=normalization_client,
                settings=settings.normalization,
                storage=data_storage,
            ),
        ).invoke,
    ]

    engine_hub = TtsEngineHub(
        max_concurrent_sentences_per_model=settings.max_concurrent_sentences_per_model,
        middlewares=middlewares,
        engine_manager=engine_manager,
        data_storage=data_storage,
    )

    logger.info(f"Starting server on {settings.uri}")

    tasks = [
        engine_manager.warmup(),
        server.run(
            partial(
                TtsEngineHubEventHandler,
                engine_hub,
                data_storage,
                settings.app_name,
                settings.streaming,
                settings.env_type == "development",
            )
        ),
    ]

    if settings.zeroconf:
        tasks.append(register_zeroconf_server(settings.zeroconf, server))

    server_task = asyncio.gather(*tasks)

    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, server_task.cancel)
    loop.add_signal_handler(signal.SIGTERM, server_task.cancel)

    try:
        await server_task
    except asyncio.CancelledError:
        logger.info("Server stopped")
    finally:
        await engine_manager.close()

        if normalization_client is not None:
            await normalization_client.close()

        loop.remove_signal_handler(signal.SIGINT)
        loop.remove_signal_handler(signal.SIGTERM)


def run() -> None:
    """Start the server, and stop it without a traceback on Ctrl-C.

    This is what the installed command and `python -m src.main` both call, so the two
    ways in start the server identically. Logging is configured here, at start-up,
    rather than at import: importing this module must not read the configuration.
    """
    setup_logging()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
