import asyncio
import os
import signal
from functools import partial
from urllib.parse import urlparse

from loguru import logger
from openai import AsyncOpenAI
from wyoming.server import AsyncServer, AsyncTcpServer

from src.config import (
    NormalizationSettings,
    OpenAiSettings,
    Settings,
    TorchSettings,
    get_settings,
)
from src.handler import TtsEngineHubEventHandler
from src.logger import setup_logging
from src.predefined_data import PredefinedConfigDataBuilder
from src.tts.data_storage import DataStorage, InMemoryDataStorage
from src.tts.engine_factory import TtsEngineFactory
from src.tts.engine_hub import TtsEngineHub
from src.tts.engine_manager import TtsEngineManager
from src.tts.middleware import (
    FramingMiddleware,
    NormalizeTextMiddleware,
    ResolveLanguageMiddleware,
    SplitSentencesMiddleware,
)
from src.tts.models import BackendType, EngineType
from src.tts.preprocessing import (
    TextNormalizerFactory,
    TextSentencizerFactory,
    unreachable_normalization_prompts,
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


def warn_unreachable_prompts(settings: NormalizationSettings, data_storage: DataStorage):
    """Say which configured normalization prompts can never be selected.

    Reported rather than refused: an unreachable prompt is inert, so the server still
    synthesizes, and a prompt for a Language no served Model Info declares yet is a
    staged configuration rather than a mistake. What it must not be is silent — the
    symptom otherwise is text that quietly comes back unnormalized.
    """
    unreachable = unreachable_normalization_prompts(settings, data_storage)
    for text_format, languages in unreachable.items():
        logger.warning(
            "Normalization prompts for {languages} under '{text_format}' are keyed by a "
            "Language no Model Info this instance serves declares, so they are never "
            "selected. Prompts are keyed by the Language itself, not by a locale with a "
            "region suffix.",
            languages=", ".join(sorted(languages)),
            text_format=text_format,
        )


def validate_prompt_references(settings: Settings, data_storage: DataStorage) -> None:
    """Refuse a reference to a prompt id the storage holds no Prompt for.

    Both homes of a reference are checked in one pass — the server-wide
    normalization settings and a Voice's normalization in config.yml — so one
    error names every offender rather than failing at the first: an operator
    fixing a typo should see all of them at once. The Prompts themselves are read
    from storage, which startup has already populated from the config registry.

    This is not the same as a request that resolves no prompt at all. There, no
    reference was made — nothing was configured for that Language — and that stays
    a quiet "normalization off" rather than an error.
    """
    offenders: list[str] = []

    def check(prompt_id: str | None, reference: str) -> None:
        if prompt_id is not None and data_storage.get_prompt(prompt_id) is None:
            offenders.append(f"{reference} references '{prompt_id}'")

    for text_format, format_settings in (
        ("text", settings.normalization.text),
        ("ssml", settings.normalization.ssml),
    ):
        for language, prompt_id in (format_settings.prompts or {}).items():
            check(prompt_id, f"normalization.{text_format}.prompts.{language}")

    for voice_normalization in data_storage.get_voice_normalizations():
        check(
            voice_normalization.prompt_id,
            f"voice '{voice_normalization.voice_id}' "
            f"normalization.{voice_normalization.language}."
            f"{voice_normalization.text_format.value}.prompt_id",
        )

    if offenders:
        raise ValueError("Undeclared prompt id(s): " + "; ".join(sorted(offenders)))


def validate_proxy_config(settings: Settings) -> None:
    """Refuse an enabled Proxy Model Info whose proxy configuration is unusable.

    The checks stay inside the proxy configuration: `proxy_config` must be present,
    its `base_url` must be a non-blank http(s) URL, its `api_key_env` must name a
    process environment variable holding a non-empty value, and `upstream_id` must
    be declared rather than inherited from the local id. The key comes only from
    `os.environ` — no `.env` lookup and no conventional provider variable — because
    a model names its own variable explicitly.

    Every offender is reported in one error naming its Model Info and field, so an
    operator fixing a configuration sees all of it at once. Disabled entries stay
    inert. SSML support, `proxy_config` on other families and family/backend
    compatibility are left to the checks that already handle them later.
    """
    offenders: list[str] = []
    for model_id, model in settings.models.items():
        if not model.enabled or model.engine_type is not EngineType.PROXY:
            continue

        if model.proxy_config is None:
            offenders.append(f"Model '{model_id}' proxy_config: is required by a Proxy Model Info")
        else:
            base_url = (model.proxy_config.base_url or "").strip()
            parsed = urlparse(base_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                offenders.append(
                    f"Model '{model_id}' base_url: '{model.proxy_config.base_url}' "
                    "is not a non-blank http(s) URL"
                )

            variable = model.proxy_config.api_key_env or ""
            if not variable.strip():
                offenders.append(
                    f"Model '{model_id}' api_key_env: must name an environment variable"
                )
            elif not os.environ.get(variable, "").strip():
                offenders.append(
                    f"Model '{model_id}' api_key_env: names '{variable}', which is unset or "
                    "empty in the process environment"
                )

        if not (model.upstream_id or "").strip():
            offenders.append(
                f"Model '{model_id}' upstream_id: must be declared, not inherited from the id"
            )

    if offenders:
        raise ValueError("Invalid proxy Model Info(s): " + "; ".join(offenders))


async def main():
    settings = get_settings()

    if settings.env_type == "development":
        logger.debug(settings)

    validate_proxy_config(settings)

    data_storage = InMemoryDataStorage(PredefinedConfigDataBuilder(settings).build())

    if settings.requires_backend(BackendType.TORCH):
        setup_torch_backend(settings.torch)

    server = AsyncServer.from_uri(settings.uri)

    normalization_client = create_openai_client(settings.normalization.openai)
    validate_prompt_references(settings, data_storage)
    warn_unreachable_prompts(settings.normalization, data_storage)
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
