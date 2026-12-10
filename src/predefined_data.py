"""Assemble the Predefined Data an instance serves from its configuration."""

import os
from collections.abc import Iterator
from urllib.parse import urlparse

from loguru import logger

from src.config import ModelConfig, Settings
from src.tts.models import (
    EngineType,
    ModelInfo,
    PredefinedData,
    Prompt,
    ProxyConfig,
    TextFormat,
    Voice,
    VoiceNormalization,
)


def _voice_id(model_id: str, voice_name: str) -> str:
    """The id a Voice on this Model Info is addressed by."""
    return f"{model_id}-{voice_name}"


def _enabled_models(models: dict[str, ModelConfig]) -> Iterator[tuple[str, ModelConfig]]:
    """Yield Enabled Model Infos, naming one flagged for warm-up that cannot be served."""
    for model_id, model in models.items():
        if not model.enabled:
            if model.warmup:
                logger.warning(
                    "Model '{model_id}' is flagged for warm-up but is disabled, so it "
                    "cannot be warmed and stays cold",
                    model_id=model_id,
                )
            continue
        yield model_id, model


def _voice_normalizations(
    served: tuple[tuple[str, ModelConfig], ...],
) -> Iterator[VoiceNormalization]:
    """Yield the VoiceNormalizations declared by Enabled Model Infos' Voices."""
    for model_id, model in served:
        for voice in model.voices:
            voice_id = _voice_id(model_id, voice.name)
            for language, formats in (voice.normalization or {}).items():
                for text_format_str, declared in formats.items():
                    try:
                        text_format = TextFormat(text_format_str)
                    except ValueError:
                        continue

                    yield VoiceNormalization(
                        voice_id=voice_id,
                        text_format=text_format,
                        language=language,
                        type=declared.type,
                        enabled=declared.enabled,
                        prompt_id=declared.prompt_id,
                    )


def _proxy_offenders(model_id: str, model: ModelConfig) -> list[str]:
    """Faults in one enabled Proxy Model Info's provider configuration.

    `proxy_config` must be present; `base_url` must be a non-blank http(s) URL;
    `api_key_env` must be non-blank and name a process environment variable
    holding a non-empty value; `upstream_id` must be declared rather than
    inherited from the local id. The key comes only from `os.environ` — no
    `.env` lookup and no conventional provider variable. Each offender names
    the Model Info and field.
    """
    offenders: list[str] = []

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

        key_variable = model.proxy_config.api_key_env or ""
        if not key_variable.strip():
            offenders.append(f"Model '{model_id}' api_key_env: must name an environment variable")
        elif not os.environ.get(key_variable, "").strip():
            offenders.append(
                f"Model '{model_id}' api_key_env: names '{key_variable}', which is unset or "
                "empty in the process environment"
            )

    if not (model.upstream_id or "").strip():
        offenders.append(
            f"Model '{model_id}' upstream_id: must be declared, not inherited from the id"
        )

    return offenders


def _model_info_from_config(model_id: str, model: ModelConfig) -> ModelInfo:
    """Build one Model Info; an absent or blank Upstream Id falls back to the local id, a declared one is trimmed."""
    return ModelInfo(
        id=model_id,
        engine_type=model.engine_type,
        backend_type=model.backend_type,
        proxy_config=(
            ProxyConfig(
                base_url=model.proxy_config.base_url,
                api_key_env=model.proxy_config.api_key_env,
            )
            if model.proxy_config is not None
            else None
        ),
        languages=tuple(model.languages),
        upstream_id=(model.upstream_id or "").strip() or model_id,
        ssml_supported=model.ssml_supported,
        language_auto_detected=model.language_auto_detected,
        hash_prefix=model.hash_prefix or None,
        revision=model.revision or None,
        warmup=model.warmup,
    )


class PredefinedConfigDataBuilder:
    """Builds the served catalogue from one instance's Settings.

    Startup and the benchmark obtain Predefined Data here, so the assembly has a
    single entry point. A disabled Model Info is dropped, together with its
    Voices and their normalization overrides, so it cannot reach discovery or
    warming at all. An enabled one keeps the `warmup` flags its entry declared.
    Each `prompts` registry entry becomes a Prompt keyed by its id. Every
    collection is built as a tuple.

    The builder returns data; the caller indexes it.
    """

    def __init__(self, settings: Settings):
        self._settings = settings

    def build(self) -> PredefinedData:
        """The Predefined Data these Settings declare, with disabled entries dropped."""
        # Materialised once: the warning for a disabled Model Info is issued here, and
        # every collection below is built from this one view of the Enabled Model Infos.
        served = tuple(_enabled_models(self._settings.models))

        # Every offender across every enabled Proxy Model Info is reported in one
        # error, before any other data is assembled. Disabled entries are inert.
        offenders = [
            offender
            for model_id, model in served
            if model.engine_type is EngineType.PROXY
            for offender in _proxy_offenders(model_id, model)
        ]
        if offenders:
            raise ValueError("Invalid proxy Model Info(s): " + "; ".join(offenders))

        model_infos = tuple(_model_info_from_config(model_id, model) for model_id, model in served)

        voices = tuple(
            Voice(
                id=_voice_id(model_id, voice.name),
                name=voice.name,
                speaker=(voice.speaker or "").strip() or voice.name,
                model_id=model_id,
                ref_audio=voice.ref_audio or None,
                ref_text=voice.ref_text or None,
                instruct=voice.instruct or None,
                warmup=voice.warmup,
            )
            for model_id, model in served
            for voice in model.voices
        )

        voice_normalizations = tuple(_voice_normalizations(served))

        prompt_values = tuple(
            Prompt(id=prompt_id, text=prompt.text, model=prompt.model)
            for prompt_id, prompt in (self._settings.prompts or {}).items()
        )

        return PredefinedData(
            models=model_infos,
            voices=voices,
            voice_normalizations=voice_normalizations,
            prompts=prompt_values,
        )
