import os
from collections.abc import Callable

from openai import AsyncOpenAI

from src.config import Settings
from src.tts.engine import TtsEngine
from src.tts.models import ModelInfo
from src.tts.openai_engine import OpenAiTtsEngine
from src.tts.qwen3_engine import Qwen3TtsEngine
from src.tts.silero_engine import SileroTtsEngine


class TtsEngineFactory:
    def __init__(
        self,
        settings: Settings,
        openai_client_factory: Callable[..., AsyncOpenAI] | None = None,
    ):
        self._openai_client_factory = openai_client_factory
        self._builders: dict[str, Callable[[ModelInfo], TtsEngine]] = {
            # key: "{engine_type}__{backend_type}"
            "silero__torch": lambda model_info: SileroTtsEngine(
                model_info=model_info,
                device=settings.torch.device,
                sample_rate=settings.silero.sample_rate,
                models_dir=settings.models_dir,
                models_yml_url=str(settings.silero.models_yml_url),
                models_yml_hash=settings.silero.models_yml_hash,
            ),
            "qwen3__torch": lambda model_info: Qwen3TtsEngine(
                model_info=model_info,
                device=settings.torch.device,
                models_dir=settings.models_dir,
                voice_prompt_capacity=settings.max_voice_prompts,
            ),
            "proxy__openai": self._create_openai_engine,
        }

    def _create_openai_engine(self, model_info: ModelInfo) -> OpenAiTtsEngine:
        """Build a Proxy engine from the service it names and its process-environment key.

        The named variable is the only source of the key: no dotenv file and no
        conventional provider variable is consulted on the model's behalf.
        """
        proxy_config = model_info.proxy_config
        if proxy_config is None:
            raise ValueError(
                f"Model '{model_info.id}' declares the openai backend without a proxy_config"
            )

        variable = proxy_config.api_key_env
        api_key = os.environ.get(variable, "").strip() if variable else ""
        if not api_key:
            raise ValueError(
                f"Model '{model_info.id}' names environment variable '{variable}' in "
                "api_key_env, but it is unset or empty in the process environment"
            )

        return OpenAiTtsEngine(
            model_info=model_info,
            base_url=proxy_config.base_url,
            api_key=api_key,
            client_factory=self._openai_client_factory,
        )

    def create(self, model_info: ModelInfo) -> TtsEngine:
        """Build the engine a Model Info declares through its family and backend."""
        if model_info is None:
            raise TypeError("model cannot be None")

        backend_type = model_info.backend_type
        builder = self._builders.get(f"{model_info.engine_type.value}__{backend_type.value}")

        if builder is None:
            raise ValueError(
                f"No TTS engine registered for family '{model_info.engine_type.value}' "
                f"with backend '{backend_type.value}'"
            )

        return builder(model_info)
