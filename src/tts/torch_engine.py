from abc import abstractmethod

import torch
from loguru import logger

from src.tts.engine import TtsEngine
from src.tts.models import ModelInfo, Voice


class TorchTtsEngine(TtsEngine):
    @property
    def device(self) -> torch.device | None:
        return self._device

    def __init__(self, model_info: ModelInfo, device: str):
        super().__init__(model_info)

        self._target_device = device
        self._device: torch.device | None = None

    async def _warmup(self, voices: list[Voice] | None = None) -> bool:
        device = self._resolve_device()

        logger.debug(
            "Warming up model '{model_id}' on '{device}'",
            model_id=self._model_info.id,
            device=device.type,
        )

        result = await self._warmup_on_device(device, voices)

        if result:
            self._device = device

        return result

    def _resolve_device(self) -> torch.device:
        try:
            device = torch.device(self._target_device)
        except RuntimeError:
            logger.warning(
                "Invalid device string '{device}'. Falling back to cpu.", device=self._target_device
            )
            return torch.device("cpu")

        if device.type == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available. Falling back to cpu.")
            return torch.device("cpu")
        elif device.type == "mps" and (
            not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available()
        ):
            logger.warning("MPS requested but not available/supported. Falling back to cpu.")
            return torch.device("cpu")
        elif device.type == "xpu" and (not hasattr(torch, "xpu") or not torch.xpu.is_available()):
            logger.warning("XPU requested but not available/supported. Falling back to cpu.")
            return torch.device("cpu")

        return device

    @abstractmethod
    async def _warmup_on_device(
        self, device: torch.device, voices: list[Voice] | None = None
    ) -> bool:
        ...
