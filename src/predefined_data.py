"""Assemble the Predefined Data an instance serves from its configuration."""

from src.config import Settings, config_to_predefined_data
from src.tts.models import PredefinedData


class PredefinedConfigDataBuilder:
    """Builds the served catalogue from one instance's Settings.

    Startup and the benchmark obtain Predefined Data here, so the assembly has a
    single entry point. For now it delegates to the configuration module's
    translator; the translator's assembly moves behind this seam next.
    """

    def __init__(self, settings: Settings):
        self._settings = settings

    def build(self) -> PredefinedData:
        """The Predefined Data these Settings declare, with disabled entries dropped."""
        return config_to_predefined_data(self._settings.models, self._settings.prompts)
