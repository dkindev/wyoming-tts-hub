"""Assemble the Predefined Data an instance serves from its configuration."""

import os
from collections.abc import Iterator
from urllib.parse import urlparse

from loguru import logger

from src.config import (
    ModelConfig,
    NormalizationSettings,
    Settings,
    TextFormatNormalizationSettings,
)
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

_DeferredWarning = tuple[str, dict[str, str]]
"""A deferred warning: the message template and the kwargs it interpolates."""

_DISABLED_WARMUP_MESSAGE = (
    "Model '{model_id}' is flagged for warm-up but is disabled, so it "
    "cannot be warmed and stays cold"
)

_UNREACHABLE_PROMPT_MESSAGE = (
    "Normalization prompts for {languages} under '{text_format}' are keyed by a "
    "Language no Model Info this instance serves declares, so they are never "
    "selected. Prompts are keyed by the Language itself, not by a locale with a "
    "region suffix."
)

_UNDECLARED_LANGUAGE_MESSAGE = (
    "Voice '{voice_id}' has a VoiceNormalization for Language '{language}', "
    "which Model Info '{model_id}' does not declare, so it can never be selected "
    "because a request's Language is validated against the Model Info. "
    "Declared Languages: {declared}"
)


def _voice_id(model_id: str, voice_name: str) -> str:
    """The id a Voice on this Model Info is addressed by."""
    return f"{model_id}-{voice_name}"


def _enabled_models(
    models: dict[str, ModelConfig], warnings: list[_DeferredWarning]
) -> Iterator[tuple[str, ModelConfig]]:
    """Yield Enabled Model Infos, collecting one flagged for warm-up that cannot be served."""
    for model_id, model in models.items():
        if not model.enabled:
            if model.warmup:
                warnings.append((_DISABLED_WARMUP_MESSAGE, {"model_id": model_id}))
            continue
        yield model_id, model


def _voice_normalizations(
    served: tuple[tuple[str, ModelConfig], ...],
    text_format_offenders: list[str],
) -> Iterator[VoiceNormalization]:
    """Yield the VoiceNormalizations declared by Enabled Model Infos' Voices.

    A key naming no Text Format can never produce a VoiceNormalization; it is
    collected into `text_format_offenders`, naming the Model Info, Voice,
    Language and key, rather than silently dropped. Such keys are not checked on
    disabled Model Infos, which contribute nothing.
    """
    valid_text_format_keys = ", ".join(text_format.value for text_format in TextFormat)
    for model_id, model in served:
        for voice in model.voices:
            voice_id = _voice_id(model_id, voice.name)
            for language, formats in (voice.normalization or {}).items():
                for text_format_str, declared in formats.items():
                    try:
                        text_format = TextFormat(text_format_str)
                    except ValueError:
                        text_format_offenders.append(
                            f"Model '{model_id}' Voice '{voice.name}' "
                            f"Language '{language}' key '{text_format_str}': "
                            f"unknown text format key; valid keys are: {valid_text_format_keys}"
                        )
                        continue

                    yield VoiceNormalization(
                        voice_id=voice_id,
                        text_format=text_format,
                        language=language,
                        type=declared.type,
                        enabled=declared.enabled,
                        prompt_id=declared.prompt_id,
                    )


def _duplicate_voice_id_offenders(voices: tuple[Voice, ...]) -> list[str]:
    """Every Voice id derived by two served Voices, naming both declarations.

    A Voice id is `<model id>-<voice name>`; a collision would silently
    overwrite one Voice with the other. Only served Voices are considered; a
    disabled Model Info contributes none.
    """
    declaring: dict[str, tuple[str, str]] = {}
    offenders: list[str] = []
    for voice in voices:
        first = declaring.get(voice.id)
        if first is None:
            declaring[voice.id] = (voice.model_id, voice.name)
            continue

        first_model, first_voice = first
        offenders.append(
            f"Voice id '{voice.id}' is derived by both "
            f"Model '{first_model}' Voice '{first_voice}' and "
            f"Model '{voice.model_id}' Voice '{voice.name}'"
        )

    return offenders


def _undeclared_language_warnings(
    served: tuple[tuple[str, ModelConfig], ...],
    voice_normalizations: tuple[VoiceNormalization, ...],
) -> list[_DeferredWarning]:
    """Served VoiceNormalizations naming a Language their Model Info does not declare.

    Such an override can never be selected: a request's Language is validated
    against the Model Info, which advertises only its declared Languages. One
    warning per Voice and Language. Only served Model Infos are consulted.
    """
    voice_to_model: dict[str, tuple[str, ModelConfig]] = {
        _voice_id(model_id, voice.name): (model_id, model)
        for model_id, model in served
        for voice in model.voices
    }

    warnings: list[_DeferredWarning] = []
    checked: set[tuple[str, str]] = set()
    for voice_normalization in voice_normalizations:
        key = (voice_normalization.voice_id, voice_normalization.language)
        if key in checked:
            continue
        checked.add(key)

        voice_id = voice_normalization.voice_id
        language = voice_normalization.language
        model_id, model = voice_to_model[voice_id]
        if language in model.languages:
            continue

        warnings.append(
            (
                _UNDECLARED_LANGUAGE_MESSAGE,
                {
                    "voice_id": voice_id,
                    "model_id": model_id,
                    "language": language,
                    "declared": ", ".join(model.languages),
                },
            )
        )

    return warnings


def _normalization_formats(
    normalization: NormalizationSettings,
) -> tuple[tuple[str, TextFormatNormalizationSettings], ...]:
    """Each Text Format's server-wide settings, keyed by its name."""
    return (
        ("text", normalization.text),
        ("ssml", normalization.ssml),
    )


def _prompt_reference_offenders(
    normalization: NormalizationSettings,
    voice_normalizations: tuple[VoiceNormalization, ...],
    prompts: tuple[Prompt, ...],
) -> list[str]:
    """Every reference to a prompt id no assembled Prompt is keyed by.

    Both homes of a reference are checked in one pass — the server-wide
    normalization settings and a served Voice's normalization — so one error
    names every offender rather than failing at the first. A reference left
    unmade, or one on a disabled Model Info, checks nothing.

    This is not the same as a request that resolves no prompt at all. There, no
    reference was made — nothing was configured for that Language — and that
    stays a quiet "normalization off" rather than an error.
    """
    offenders: list[str] = []
    prompt_ids = {prompt.id for prompt in prompts}

    def check(prompt_id: str | None, reference: str) -> None:
        if prompt_id is not None and prompt_id not in prompt_ids:
            offenders.append(f"{reference} references '{prompt_id}'")

    for text_format, format_settings in _normalization_formats(normalization):
        for language, prompt_id in (format_settings.prompts or {}).items():
            check(prompt_id, f"normalization.{text_format}.prompts.{language}")

    for voice_normalization in voice_normalizations:
        check(
            voice_normalization.prompt_id,
            f"voice '{voice_normalization.voice_id}' "
            f"normalization.{voice_normalization.language}."
            f"{voice_normalization.text_format.value}.prompt_id",
        )

    return offenders


def _unreachable_prompt_warnings(
    normalization: NormalizationSettings, served: tuple[tuple[str, ModelConfig], ...]
) -> list[_DeferredWarning]:
    """Server-wide prompts keyed by a Language no served Model Info declares.

    A prompt keyed any other way is written but never selected, because a
    request's Language is always one a Model Info declared — so this is where a
    spelling mistake surfaces, at startup, rather than as text that silently
    came back unnormalized. Only server-wide per-Language prompts are
    considered; only Enabled Model Infos are consulted: a Language declared by
    one the instance does not serve leaves its prompt unused until that Model
    Info is activated, which is a staged configuration rather than a mistake.
    """
    declared = {language for _, model in served for language in model.languages}

    warnings: list[_DeferredWarning] = []
    for text_format, format_settings in _normalization_formats(normalization):
        if not format_settings.prompts:
            continue

        unreachable_languages = set(format_settings.prompts) - declared
        if unreachable_languages:
            warnings.append(
                (
                    _UNREACHABLE_PROMPT_MESSAGE,
                    {
                        "languages": ", ".join(sorted(unreachable_languages)),
                        "text_format": text_format,
                    },
                )
            )

    return warnings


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
        """The Predefined Data these Settings declare, with disabled entries dropped.

        Every fatal startup check lives here. Every offender across every
        enabled Model Info — a Voice id derived by two served Voices, an unknown
        Text Format key under a served Voice, an unusable Proxy configuration, a
        reference to a Prompt no assembled Prompt is keyed by — is reported in
        one aggregated error naming every offender at once; disabled entries are
        inert. No warning is emitted until every fatal check has passed: all
        warnings are collected during assembly and emitted only by a successful
        build.
        """
        # Materialised once: every collection below is built from this one view
        # of the Enabled Model Infos. Warnings are collected, not emitted.
        warnings: list[_DeferredWarning] = []
        served = tuple(_enabled_models(self._settings.models, warnings))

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

        text_format_offenders: list[str] = []
        voice_normalizations = tuple(_voice_normalizations(served, text_format_offenders))

        prompt_values = tuple(
            Prompt(id=prompt_id, text=prompt.text, model=prompt.model)
            for prompt_id, prompt in (self._settings.prompts or {}).items()
        )

        normalization = self._settings.normalization

        proxy_offenders = [
            offender
            for model_id, model in served
            if model.engine_type is EngineType.PROXY
            for offender in _proxy_offenders(model_id, model)
        ]
        prompt_offenders = _prompt_reference_offenders(
            normalization=normalization,
            voice_normalizations=voice_normalizations,
            prompts=prompt_values,
        )
        duplicate_voice_id_offenders = _duplicate_voice_id_offenders(voices)
        offenders = (
            duplicate_voice_id_offenders
            + text_format_offenders
            + proxy_offenders
            + prompt_offenders
        )
        if offenders:
            if proxy_offenders and not (
                duplicate_voice_id_offenders or text_format_offenders or prompt_offenders
            ):
                heading = "Invalid proxy Model Info(s): "
            elif prompt_offenders and not (
                duplicate_voice_id_offenders or text_format_offenders or proxy_offenders
            ):
                heading = "Undeclared prompt id(s): "
            else:
                heading = "Invalid configuration: "
            raise ValueError(heading + "; ".join(sorted(offenders)))

        warnings.extend(_undeclared_language_warnings(served, voice_normalizations))
        warnings.extend(_unreachable_prompt_warnings(normalization, served))

        for message, kwargs in warnings:
            logger.warning(message, **kwargs)

        return PredefinedData(
            models=model_infos,
            voices=voices,
            voice_normalizations=voice_normalizations,
            prompts=prompt_values,
        )
