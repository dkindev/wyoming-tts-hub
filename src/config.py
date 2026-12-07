import argparse
import os
import re
from collections.abc import Iterator
from functools import lru_cache
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, Field, HttpUrl, ValidationError, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from src import __metadata__
from src.tts.models import (
    BackendType,
    EngineType,
    ModelInfo,
    NormalizationType,
    PredefinedData,
    Prompt,
    ProxyConfig,
    TextFormat,
    Voice,
    VoiceNormalization,
)


class TorchSettings(BaseModel):
    device: str = Field(
        default="cpu",
        description="Device to run TTS model on: 'cpu', 'cuda', etc. Falls back to 'cpu' at runtime if unavailable.",
    )
    """Device to run TTS model on: 'cpu', 'cuda', etc. Falls back to 'cpu' at runtime if unavailable."""

    num_threads: int = Field(
        default=4,
        ge=1,
        description="Number of PyTorch intra-op threads (torch.set_num_threads).",
    )
    """Number of PyTorch intra-op threads (torch.set_num_threads)."""

    num_interop_threads: int = Field(
        default=1,
        ge=1,
        description="Number of PyTorch inter-op threads (torch.set_num_interop_threads).",
    )
    """Number of PyTorch inter-op threads (torch.set_num_interop_threads)."""

    flush_denormal: bool = Field(
        default=True,
        description="Flush denormal floats for performance (torch.set_flush_denormal).",
    )
    """Flush denormal floats for performance (torch.set_flush_denormal)."""


class PromptConfig(BaseModel):
    text: str = Field(description="Instruction text for LLM-based text normalization.")
    """Instruction text for LLM-based text normalization."""

    model: str = Field(description="LLM model name to normalize with.")
    """LLM model name to normalize with."""


class VoiceNormalizationConfig(BaseModel):
    """One Voice's normalization override for a Language and Text Format."""

    enabled: bool = True
    type: NormalizationType = NormalizationType.SIMPLE
    prompt_id: str | None = None


class VoiceConfig(BaseModel):
    """A Voice declared alongside its Model Info in config.yml."""

    name: str
    speaker: str | None = None
    ref_audio: str | None = None
    ref_text: str | None = None
    instruct: str | None = None
    warmup: bool = False
    """Build this Voice's Voice Prompt when its engine warms, rather than on first use."""

    normalization: dict[str, dict[str, VoiceNormalizationConfig]] | None = None
    """Per-Language, per-Text-Format overrides keyed by `text` or `ssml`."""

    @field_validator("name", mode="before")
    @classmethod
    def name_must_not_be_blank(cls, value: object) -> object:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("'name' must be a non-empty string")
        return value


class ProxyEndpointConfig(BaseModel):
    """How a Proxy Model Info reaches its provider, declared in config.yml."""

    base_url: str
    """The provider service's API base URL."""

    api_key_env: str
    """The process environment variable holding the API key. Mandatory, with no fallback."""


class ModelConfig(BaseModel):
    """A Model Info and its Voices, keyed by model id in config.yml."""

    engine_type: EngineType
    backend_type: BackendType = BackendType.TORCH
    """The backend that executes this Model Info. An absent value means torch."""

    proxy_config: ProxyEndpointConfig | None = None
    """The provider connection a Proxy Model Info delegates to. Not needed by local models."""

    languages: list[str]
    ssml_supported: bool = False
    language_auto_detected: bool = False
    hash_prefix: str | None = None
    revision: str | None = None
    upstream_id: str | None = None
    enabled: bool = True
    """A disabled Model Info contributes no Voice, Language, engine load or download."""

    warmup: bool = False
    """Preload this Model Info at startup rather than on the first request."""

    voices: list[VoiceConfig] = Field(default_factory=list)

    @field_validator("engine_type", mode="before")
    @classmethod
    def parse_engine_type(cls, value: object) -> object:
        families = ", ".join(engine_type.value for engine_type in EngineType)
        if isinstance(value, EngineType):
            return value
        if value is None:
            raise ValueError(f"missing required 'engine_type' (one of: {families})")
        try:
            return EngineType(value)
        except (ValueError, TypeError):
            raise ValueError(
                f"unknown 'engine_type' {value!r} (expected one of: {families})"
            ) from None

    @field_validator("backend_type", mode="before")
    @classmethod
    def parse_backend_type(cls, value: object) -> object:
        backends = ", ".join(backend.value for backend in BackendType)
        if isinstance(value, BackendType):
            return value
        if value is None:
            return BackendType.TORCH
        try:
            return BackendType(value)
        except (ValueError, TypeError):
            raise ValueError(
                f"unknown 'backend_type' {value!r} (expected one of: {backends})"
            ) from None

    @field_validator("languages")
    @classmethod
    def languages_must_not_be_empty(cls, value: list[str]) -> list[str]:
        languages = [language.strip() for language in value if language.strip()]
        if not languages:
            raise ValueError("'languages' must be a non-empty list")
        return languages

    @field_validator("voices")
    @classmethod
    def voice_names_must_be_unique(cls, value: list[VoiceConfig]) -> list[VoiceConfig]:
        seen: set[str] = set()
        for voice in value:
            if voice.name in seen:
                raise ValueError(f"duplicate voice name {voice.name!r}")
            seen.add(voice.name)
        return value


class TextFormatNormalizationSettings(BaseModel):
    enabled: bool = Field(
        default=False,
        description="Enable normalization.",
    )
    """Enable normalization."""

    type: NormalizationType = Field(
        default=NormalizationType.SIMPLE, description="Normalizer type (simple, openai)."
    )
    """Normalizer type (simple, openai)."""

    prompts: dict[str, str] | None = Field(
        default_factory=dict,
        description="A mapping of Language to a prompt id in the top-level prompts registry.",
    )
    """A mapping of Language to a prompt id in the top-level `prompts` registry."""


class OpenAiSettings(BaseModel):
    base_url: str = Field(
        default="",
        description="Base URL for OpenAI-compatible API.",
    )
    """Base URL for OpenAI-compatible API."""

    api_key: str = Field(
        default="",
        description="API key for OpenAI-compatible API.",
    )
    """API key for OpenAI-compatible API."""

    @model_validator(mode="after")
    def fallback_to_standard_openai_envs(self) -> "OpenAiSettings":
        # If after all sources (YAML, CLI, TTS_*) the fields remains empty
        # use standart OpenAI envs
        if not self.api_key:
            standard_key = os.environ.get("OPENAI_API_KEY")
            if standard_key:
                self.api_key = standard_key

        if not self.base_url:
            standard_url = os.environ.get("OPENAI_BASE_URL")
            if standard_url:
                self.base_url = standard_url

        return self


class NormalizationSettings(BaseModel):
    timeout: float = Field(
        default=5,
        ge=1,
        description="Timeout for input text normalization in seconds.",
    )
    """Timeout for input text normalization in seconds."""

    max_concurrent_sentences_per_request: int = Field(
        default=2,
        ge=1,
        description="Maximum concurrent sentences per request for normalization.",
    )
    """Maximum concurrent sentences per request for normalization."""

    text: TextFormatNormalizationSettings = Field(default_factory=TextFormatNormalizationSettings)
    ssml: TextFormatNormalizationSettings = Field(default_factory=TextFormatNormalizationSettings)
    openai: OpenAiSettings = Field(default_factory=OpenAiSettings)


class SileroSettings(BaseModel):
    sample_rate: Literal[8000, 16000, 24000, 48000] = Field(
        default=48000,
        description="Audio sample rate in Hz (8000, 16000, 24000, 48000).",
    )
    """Audio sample rate in Hz (8000, 16000, 24000, 48000)."""

    @field_validator("sample_rate", mode="before")
    @classmethod
    def coerce_sample_rate(cls, v: object) -> object:
        if isinstance(v, str):
            return int(v)
        return v

    models_yml_url: HttpUrl = Field(
        default="https://raw.githubusercontent.com/snakers4/silero-models/refs/heads/master/models.yml",
        description="URL to the Silero models.yml registry file.",
    )
    """URL to the Silero models.yml registry file."""

    models_yml_hash: str = Field(
        default="",
        description="SHA-256 hash of the Silero models.yml file for integrity verification. Set empty to skip validation.",
    )
    """SHA-256 hash of the Silero models.yml file for integrity verification. Set empty to skip validation."""

    @field_validator("models_yml_hash")
    @classmethod
    def models_yml_hash_must_be_valid(cls, v: str) -> str:
        if v and not v.strip():
            return ""
        if v:
            import re

            if not re.fullmatch(r"[a-f0-9]{64}", v.lower()):
                raise ValueError(
                    "models_yml_hash must be a 64-character hex string or empty to skip validation"
                )
        return v


class Settings(BaseSettings):
    app_name: str = Field(
        default="Wyoming TTS Hub",
        description="Application name. Used as a Wyoming service name.",
    )
    """Application name. Used as a Wyoming service name."""

    env_type: Literal["development", "production"] = Field(
        default="development",
        description="Application environment type. Controls error detail level and other environment-specific behavior.",
    )
    """Application environment type. Controls error detail level and other environment-specific behavior."""

    uri: str = Field(
        default="tcp://127.0.0.1:10200",
        description="URI for the Wyoming server.",
    )
    """URI for the Wyoming server."""

    @field_validator("uri")
    @classmethod
    def validate_tcp_uri(cls, value: str) -> str:
        pattern = r"^tcp://([a-zA-Z0-9.-]+):([0-9]{1,5})$"
        match = re.match(pattern, value)
        if not match:
            raise ValueError(f"Invalid URI format: '{value}'. Expecting 'tcp://<host>:<port>'")
        host, port_str = match.groups()
        port = int(port_str)
        if port < 1 or port > 65535:
            raise ValueError(
                f"The network port must be in the range from 1 to 65535. Passed: {port}"
            )
        return value

    zeroconf: str = Field(
        default="wyoming-tts-hub",
        description="Zeroconf discovery name. Empty string means disabled. Set to a name (e.g. 'kitchen-tts') to enable.",
    )
    """Zeroconf discovery name. Empty string means disabled. Set to a name (e.g. 'silero-tts') to enable."""

    streaming: bool = Field(
        default=True,
        description="Enable audio streaming.",
    )
    """Enable audio streaming."""

    inference_timeout: float = Field(
        default=5,
        ge=1,
        description="Timeout for inference of one sentence in seconds.",
    )
    """Timeout for inference of one sentence in seconds."""

    frame_duration: float = Field(
        default=50,
        ge=1,
        description="Frame duration in milliseconds",
    )
    """Frame duration in milliseconds"""

    max_models: int = Field(
        default=2,
        ge=1,
        description="Maximum number of models to cache in memory. Model with the lowest RPS rating is evicted when limit reached.",
    )
    """Maximum number of models to cache in memory. Model with the lowest RPS rating is evicted when limit reached."""

    max_voice_prompts: int = Field(
        default=8,
        ge=1,
        description="Maximum number of Voice Prompts to cache in memory. Least recently used is evicted when limit reached.",
    )
    """Maximum number of Voice Prompts to cache in memory per engine.

    The least recently used Voice Prompt is evicted when limit reached.
    """

    cache_half_life: int = Field(
        default=60,
        ge=1,
        description="Period of downtime in seconds during which the model's RPS will be halved.",
    )
    """Period of downtime in seconds during which the model's RPS will be halved."""

    max_concurrent_sentences_per_model: int = Field(
        default=2,
        ge=1,
        description="Maximum concurrent sentences per model.",
    )
    """Maximum concurrent sentences per model."""

    max_sentence_chars: int = Field(
        default=140,
        ge=10,
        description="Maximum character count per text sentence for TTS processing.",
    )
    """Maximum character count per text sentence for TTS processing."""

    models_dir: str = Field(
        default="models",
        description="Directory holding cached model files, parent of each engine's own layout",
    )
    """Directory holding cached model files, parent of each engine's own layout.

    A TTS Engine lays its models out under a directory of its own inside this one —
    Silero keeps its registry and weights under `silero/` — so this is the parent of
    that directory, not the directory itself.
    """

    silero: SileroSettings = Field(default_factory=SileroSettings)
    models: dict[str, ModelConfig] = Field(
        default_factory=dict,
        description="Model Infos and their Voices served by this instance, keyed by model id.",
    )
    """The Model Infos and Voices this instance serves, keyed by local model id.

    This block and `prompts` belong in `config.yml`: neither generates a CLI flag
    and neither is documented as an environment setting. It replaces the former
    allowlist and warm-up lists.
    """

    @field_validator("models", mode="before")
    @classmethod
    def validate_model_entries(cls, value: object) -> object:
        """Name the offending model and field when a model entry cannot be read."""
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("'models' must be a mapping of model ids to their configuration")

        for model_id, model_data in value.items():
            try:
                ModelConfig.model_validate(model_data)
            except ValidationError as exc:
                details = "; ".join(
                    f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
                    for error in exc.errors()
                )
                raise ValueError(f"Model '{model_id}': {details}") from exc
        return value

    prompts: dict[str, PromptConfig] = Field(
        default_factory=dict,
        description="Reusable LLM prompts for text normalization, keyed by prompt id.",
    )
    """Reusable LLM prompts for text normalization, keyed by prompt id.

    Server-wide per-Language normalization settings and a Voice's normalization
    reference an entry here by id. The block belongs in `config.yml`: it generates
    no CLI flag.
    """
    normalization: NormalizationSettings = Field(
        default_factory=NormalizationSettings,
    )
    torch: TorchSettings = Field(default_factory=TorchSettings)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="TTS_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    def requires_backend(self, backend_type: BackendType) -> bool:
        """Whether any Enabled Model Info declares this Backend."""
        return any(
            model.enabled and model.backend_type is backend_type for model in self.models.values()
        )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # CLI > ENV OS > config file > Defaults
        return (
            CliArgsSource(settings_cls),
            env_settings,
            dotenv_settings,
            CustomYamlSource(settings_cls),
            init_settings,
        )


class CustomYamlSource(YamlConfigSettingsSource):
    def __init__(self, settings_cls: type[BaseSettings]):
        env_prefix = settings_cls.model_config.get("env_prefix", "")

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--config", type=str, default=None)
        args, _ = parser.parse_known_args()

        config_path = args.config or os.environ.get(f"{env_prefix}CONFIG_PATH") or "config.yml"

        super().__init__(settings_cls, yaml_file=config_path)


class CliArgsSource(PydanticBaseSettingsSource):
    # Sections written as structured blocks rather than scalar settings: the CLI
    # generator would flatten them into flags that cannot hold them.
    _fields_to_skip = ["normalization", "silero", "prompts", "models"]

    def get_field_value(self, field, field_name):
        return None

    def __call__(self) -> dict[str, Any]:
        return self._parse_cli_args()

    def _parse_cli_args(self) -> dict[str, Any]:  # noqa: C901
        parser = argparse.ArgumentParser(
            description=__metadata__["summary"],
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )

        parser.add_argument(
            "--config", type=str, default=None, metavar="FILE_PATH", help="Path to config YML file"
        )

        schema = Settings.model_json_schema()
        properties = schema.get("properties", {})
        definitions = schema.get("$defs", {})

        cli_mapping: dict[str, list[str]] = {}

        def _add_field(prefix: list[str], field_name: str, sub_info: dict[str, Any]):
            # Skip by where a field sits in the settings schema, not by how its CLI
            # name begins: `models` is a config-file-only block, while `models_dir`
            # is its own scalar setting and must keep its flag.
            structural_root = prefix[0] if prefix else field_name
            if structural_root in self._fields_to_skip:
                return

            full_prefix = "_".join(prefix) + "_" if prefix else ""
            cli_name = f"{full_prefix}{field_name}"

            help_text = sub_info.get("description", "")
            type = sub_info.get("type")
            if type is None:
                return

            if type == "boolean":
                parser.add_argument(
                    f"--{cli_name}", action=argparse.BooleanOptionalAction, help=help_text
                )
            elif "enum" in sub_info:
                parser.add_argument(
                    f"--{cli_name}", type=str, choices=sub_info["enum"], help=help_text
                )
            elif type == "array":
                parser.add_argument(
                    f"--{cli_name}", action="append", metavar="ITEM", help=help_text
                )
            else:
                parser.add_argument(f"--{cli_name}", metavar=type, type=str, help=help_text)

            cli_mapping[cli_name] = prefix

        def _add_fields(prefix: list[str], properties: dict[str, Any]):
            for field_name, field_info in properties.items():
                if "$ref" in field_info:
                    ref_name = field_info["$ref"].split("/")[-1]
                    sub_model = definitions.get(ref_name, {})
                    sub_properties = sub_model.get("properties", {})

                    if "enum" in sub_model:
                        _add_field(prefix=prefix, field_name=field_name, sub_info=sub_model)
                        continue

                    if prefix is None:
                        root_prefix = [field_name]
                    else:
                        root_prefix = prefix.copy()
                        root_prefix.append(field_name)

                    _add_fields(prefix=root_prefix, properties=sub_properties)
                else:
                    _add_field(prefix=prefix, field_name=field_name, sub_info=field_info)

        _add_fields(prefix=None, properties=properties)

        structured_data: dict[str, Any] = {}

        args, _ = parser.parse_known_args()
        raw_args = {k: v for k, v in vars(args).items() if v is not None}
        for key, value in raw_args.items():
            if key not in cli_mapping:
                continue

            prefix = cli_mapping[key]
            if not prefix:
                structured_data[key] = value
            else:
                data = structured_data
                for prefix_part in prefix:
                    if prefix_part not in data:
                        data[prefix_part] = {}
                    data = data[prefix_part]

                sub_key = key[len("_".join(prefix)) + 1 :]
                data[sub_key] = value

        return structured_data


@lru_cache
def get_settings() -> Settings:
    return Settings()


def _served_models(models: dict[str, ModelConfig]) -> Iterator[tuple[str, ModelConfig]]:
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
            voice_id = f"{model_id}-{voice.name}"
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


def config_to_predefined_data(
    models: dict[str, ModelConfig], prompts: dict[str, PromptConfig] | None = None
) -> PredefinedData:
    """Turn the config.yml `models` and `prompts` blocks into the data the storage indexes.

    A disabled Model Info is dropped here, together with its Voices and their
    normalization overrides, so it cannot reach discovery or warming at all. An
    enabled one keeps the `warmup` flags its entry declared. Each `prompts` registry
    entry becomes a Prompt keyed by its id. Every collection is built as a tuple.
    """
    # Materialised once: the warning for a disabled Model Info is issued here, and every
    # collection below is built directly from this one view of the Enabled Model Infos.
    served = tuple(_served_models(models))

    model_infos = tuple(_model_info_from_config(model_id, model) for model_id, model in served)

    voices = tuple(
        Voice(
            id=f"{model_id}-{voice.name}",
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
        for prompt_id, prompt in (prompts or {}).items()
    )

    return PredefinedData(
        models=model_infos,
        voices=voices,
        voice_normalizations=voice_normalizations or None,
        prompts=prompt_values,
    )
