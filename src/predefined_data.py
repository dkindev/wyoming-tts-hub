"""Assemble the Predefined Data an instance serves from its configuration."""

from collections.abc import Iterator

from loguru import logger

from src.config import ModelConfig, Settings
from src.tts.models import (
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
