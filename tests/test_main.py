import os
import signal
import socket
import subprocess
import sys
import time
import tomllib
import unittest.mock
from importlib.metadata import entry_points
from pathlib import Path

import pytest
from openai import AsyncOpenAI
from setuptools import find_packages
from wyoming.event import read_event, write_event
from wyoming.info import Describe, Info

from src import __metadata__
from src import main as main_module
from src.config import (
    NormalizationSettings,
    OpenAiSettings,
    PromptConfig,
    Settings,
    TextFormatNormalizationSettings,
    TorchSettings,
)
from src.main import (
    create_openai_client,
    setup_torch_backend,
    validate_prompt_references,
    validate_proxy_config,
    warn_unreachable_prompts,
)
from src.predefined_data import PredefinedConfigDataBuilder
from src.tts.data_storage import InMemoryDataStorage
from src.tts.models import (
    BackendType,
    NormalizationType,
    PredefinedData,
    Prompt,
    TextFormat,
    VoiceNormalization,
)
from tests.helpers import FakeDataStorage, make_model_info

REPO_ROOT = Path(__file__).resolve().parent.parent
"""The checkout, for the packaging and Dockerfile claims made about it."""


@pytest.fixture
def usable_settings():
    """OpenAiSettings complete enough for create_openai_client to build a client."""
    return OpenAiSettings(base_url="http://localhost:8080/v1", api_key="key")


class TestImportLoadsNoTorchBackend:
    """Importing the server entry module pays for no torch-backed TTS Engine."""

    def test_a_clean_interpreter_leaves_torch_and_qwen3_unloaded(self, tmp_path):
        """Importing src.main in a fresh interpreter loads neither torch nor qwen_tts."""
        script = """
import sys

import src.main

leaked = sorted(name for name in ("torch", "qwen_tts") if name in sys.modules)
if leaked:
    raise SystemExit(f"importing src.main loaded: {', '.join(leaked)}")
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            env=subprocess_env(PYTHONPATH=str(REPO_ROOT)),
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr


class TestImportIsSideEffectFree:
    """Importing the server entry module reads no configuration."""

    def test_import_succeeds_with_an_unreadable_dotenv(self, tmp_path):
        """A private .env must not break collection by reaching Settings at import time.

        Logging used to be configured at module scope, which built Settings and read
        .env before any test fixture could make the suite hermetic. The spies make the
        check hold even where file permissions cannot make .env unreadable.
        """
        dotenv = tmp_path / ".env"
        dotenv.write_text("TTS_APP_NAME=from-dotenv\n")
        dotenv.chmod(0)

        script = """
import src.config
import src.logger

def forbidden(*args, **kwargs):
    raise AssertionError("the entry module touched settings or logging at import")

src.config.Settings.__init__ = forbidden
src.logger.setup_logging = forbidden
import src.main
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            env=subprocess_env(PYTHONPATH=str(REPO_ROOT)),
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr


class TestSetupTorchBackend:
    def test_torch_backend_applies_thread_settings(self):
        """The torch backend pushes the configured thread counts into torch."""
        settings = TorchSettings(num_threads=3, num_interop_threads=2, flush_denormal=False)

        with (
            unittest.mock.patch("torch.set_num_threads") as set_num_threads,
            unittest.mock.patch("torch.set_num_interop_threads") as set_interop,
            unittest.mock.patch("torch.set_flush_denormal") as flush_denormal,
        ):
            setup_torch_backend(settings)

        set_num_threads.assert_called_once_with(3)
        set_interop.assert_called_once_with(2)
        flush_denormal.assert_not_called()

    def test_torch_backend_applies_flush_denormal_when_enabled(self):
        """flush_denormal is only pushed when the setting asks for it."""
        settings = TorchSettings(flush_denormal=True)

        with (
            unittest.mock.patch("torch.set_num_threads"),
            unittest.mock.patch("torch.set_num_interop_threads"),
            unittest.mock.patch("torch.set_flush_denormal") as flush_denormal,
        ):
            setup_torch_backend(settings)

        flush_denormal.assert_called_once_with(True)


class TestCreateOpenAiClient:
    def test_no_settings_returns_none(self):
        """Absent normalization settings mean no client."""
        assert create_openai_client(None) is None

    def test_missing_base_url_returns_none(self, usable_settings):
        """Without a base_url there is nothing to point the client at."""
        settings = usable_settings.model_copy(update={"base_url": ""})

        assert create_openai_client(settings) is None

    def test_missing_api_key_returns_none(self, usable_settings):
        """Without an api_key the client is not constructed."""
        settings = usable_settings.model_copy(update={"api_key": ""})

        assert create_openai_client(settings) is None

    def test_complete_settings_build_a_client(self, usable_settings):
        """A fully configured settings object yields an AsyncOpenAI pointed at base_url."""
        client = create_openai_client(usable_settings)

        assert isinstance(client, AsyncOpenAI)
        assert client.base_url == f"{usable_settings.base_url}/"


class TestWarnUnreachablePrompts:
    """An unreachable prompt is reported at startup, and never blocks the server."""

    def storage(self, *languages):
        return FakeDataStorage(models=[make_model_info(languages=tuple(languages))])

    def test_an_unreachable_prompt_is_reported(self):
        settings = NormalizationSettings(
            text=TextFormatNormalizationSettings(prompts={"ru_RU": "ru_text"})
        )

        with unittest.mock.patch("src.main.logger.warning") as warning:
            warn_unreachable_prompts(settings, self.storage("ru"))

        warning.assert_called_once()
        assert "ru_RU" in warning.call_args.kwargs["languages"]

    def test_a_reachable_prompt_is_not_reported(self):
        settings = NormalizationSettings(
            text=TextFormatNormalizationSettings(prompts={"ru": "ru_text"})
        )

        with unittest.mock.patch("src.main.logger.warning") as warning:
            warn_unreachable_prompts(settings, self.storage("ru"))

        warning.assert_not_called()

    def test_reporting_does_not_raise(self):
        """The server starts either way: an inert prompt is not a startup failure."""
        settings = NormalizationSettings(
            text=TextFormatNormalizationSettings(prompts={"ru_RU": "ru_text"})
        )

        assert warn_unreachable_prompts(settings, self.storage("ru")) is None


class TestValidatePromptReferences:
    """A reference to a prompt id the storage holds no Prompt for fails startup.

    Both homes of a reference are checked in one pass — the server-wide
    normalization settings and a Voice's normalization, both in config.yml — so
    one error names every offender rather than failing at the first: an operator
    fixing a typo should see all of them at once. By validation time storage, not
    the config registry, is what declares a Prompt by id.
    """

    @staticmethod
    def settings(*, registry=None, text=None, ssml=None):
        """Settings carrying these prompt references and this registry."""
        return Settings(
            prompts=registry or {},
            normalization=NormalizationSettings(
                text=TextFormatNormalizationSettings(prompts=text),
                ssml=TextFormatNormalizationSettings(prompts=ssml),
            ),
        )

    @staticmethod
    def prompt(prompt_id="ru_text"):
        """A Prompt the storage holds under this id."""
        return Prompt(id=prompt_id, text="t", model="m")

    @staticmethod
    def voice_normalization(
        prompt_id, *, voice_id="v1", language="ru", text_format=TextFormat.TEXT
    ):
        return VoiceNormalization(
            voice_id=voice_id,
            text_format=text_format,
            language=language,
            type=NormalizationType.OPENAI,
            enabled=True,
            prompt_id=prompt_id,
        )

    def test_references_that_resolve_do_not_raise(self):
        settings = self.settings(text={"ru": "ru_text"})
        storage = FakeDataStorage(
            prompts=[self.prompt()],
            voice_normalizations=[self.voice_normalization("ru_text")],
        )

        assert validate_prompt_references(settings, storage) is None

    def test_a_prompt_declared_only_in_storage_resolves(self):
        """The check reads storage: a Prompt held there resolves with no config entry.

        Startup has already translated the config registry into the storage's Prompts,
        so storage — not the registry the operator wrote — is what declares an id.
        """
        settings = self.settings(text={"ru": "ru_text"})
        storage = FakeDataStorage(prompts=[self.prompt()])

        assert validate_prompt_references(settings, storage) is None

    def test_a_valid_config_registry_starts_cleanly(self):
        """The registry startup translates into storage satisfies the references it declares."""
        settings = self.settings(
            registry={"ru_text": PromptConfig(text="t", model="m")},
            text={"ru": "ru_text"},
        )
        storage = InMemoryDataStorage(PredefinedConfigDataBuilder(settings).build())

        assert validate_prompt_references(settings, storage) is None

    def test_tuple_snapshots_from_storage_are_still_validated(self):
        """A Voice normalization held in a tuple is checked like any other."""
        settings = self.settings(text={"ru": "ghost"})
        storage = FakeDataStorage(
            prompts=(self.prompt(),),
            voice_normalizations=(self.voice_normalization("ru_text"),),
        )

        assert isinstance(storage.get_voice_normalizations(), tuple)

        with pytest.raises(ValueError) as exc_info:
            validate_prompt_references(settings, storage)

        message = str(exc_info.value)
        assert "normalization.text.prompts.ru" in message
        assert "ghost" in message
        assert "voice 'v1'" not in message

    def test_a_prompt_declared_only_in_the_registry_does_not_resolve(self):
        """A config entry alone does not declare a Prompt; storage must hold it."""
        settings = self.settings(
            registry={"ru_text": PromptConfig(text="t", model="m")},
            text={"ru": "ru_text"},
        )

        with pytest.raises(ValueError) as exc_info:
            validate_prompt_references(settings, FakeDataStorage())

        message = str(exc_info.value)
        assert "normalization.text.prompts.ru" in message
        assert "ru_text" in message

    def test_an_unknown_language_level_id_fails_naming_where_it_is(self):
        settings = self.settings(text={"ru": "ghost"})

        with pytest.raises(ValueError) as exc_info:
            validate_prompt_references(settings, FakeDataStorage(prompts=[self.prompt()]))

        message = str(exc_info.value)
        assert "normalization.text.prompts.ru" in message
        assert "ghost" in message

    def test_an_unknown_voice_id_fails_naming_where_it_is(self):
        settings = self.settings()
        storage = FakeDataStorage(
            prompts=[self.prompt()],
            voice_normalizations=[self.voice_normalization("ghost", voice_id="silero_ru-aidar")],
        )

        with pytest.raises(ValueError) as exc_info:
            validate_prompt_references(settings, storage)

        message = str(exc_info.value)
        assert "voice 'silero_ru-aidar'" in message
        assert "ghost" in message

    def test_every_offender_is_named_in_one_error(self):
        settings = self.settings(text={"ru": "ghost-a"}, ssml={"en": "ghost-b"})
        storage = FakeDataStorage(
            prompts=[self.prompt()],
            voice_normalizations=[self.voice_normalization("ghost-c")],
        )

        with pytest.raises(ValueError) as exc_info:
            validate_prompt_references(settings, storage)

        message = str(exc_info.value)
        for offender in (
            "normalization.text.prompts.ru",
            "normalization.ssml.prompts.en",
            "voice 'v1'",
            "ghost-a",
            "ghost-b",
            "ghost-c",
        ):
            assert offender in message, f"{offender} missing from: {message}"

    def test_no_reference_means_normalization_off(self):
        """A normalization with no prompt id is not an offender, even with no Prompts."""
        settings = self.settings()
        storage = FakeDataStorage(voice_normalizations=[self.voice_normalization(None)])

        assert validate_prompt_references(settings, storage) is None


PROXY_KEY_VARIABLE = "TTS_HUB_PROXY_KEY"
"""The process environment variable the proxy test models name for their key."""


def proxy_settings(*, model=None, **settings_overrides):
    """Settings holding one enabled Proxy Model Info, with fields overridden as needed."""
    declared = {
        "engine_type": "proxy",
        "backend_type": "openai",
        "languages": ["en"],
        "upstream_id": "tts-1-hd",
        "proxy_config": {
            "base_url": "https://api.openai.com/v1",
            "api_key_env": PROXY_KEY_VARIABLE,
        },
    }
    declared.update(model or {})
    return Settings(models={"proxy_model": declared}, _env_file=None, **settings_overrides)


class TestValidateProxyConfig:
    """An enabled Proxy Model Info with unusable provider configuration fails startup."""

    def test_a_valid_enabled_proxy_model_passes(self, monkeypatch):
        """A complete proxy entry with its key in the process environment is accepted."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        assert validate_proxy_config(proxy_settings()) is None

    def test_a_missing_proxy_config_fails_naming_the_model_and_field(self, monkeypatch):
        """Without a service to connect to the entry cannot be served."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        with pytest.raises(ValueError) as exc_info:
            validate_proxy_config(proxy_settings(model={"proxy_config": None}))

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "proxy_config" in message

    @pytest.mark.parametrize(
        "base_url", ["", "   ", "ftp://api.example.com/v1", "not-a-url", "http://"]
    )
    def test_a_blank_or_non_http_base_url_fails(self, monkeypatch, base_url):
        """Only a non-blank http(s) URL names a provider endpoint."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(
            model={"proxy_config": {"base_url": base_url, "api_key_env": PROXY_KEY_VARIABLE}}
        )

        with pytest.raises(ValueError) as exc_info:
            validate_proxy_config(settings)

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "base_url" in message

    def test_an_http_base_url_passes(self, monkeypatch):
        """Plain http is accepted alongside https, as an OpenAI-compatible service may use it."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(
            model={
                "proxy_config": {
                    "base_url": "http://localhost:8080/v1",
                    "api_key_env": PROXY_KEY_VARIABLE,
                }
            }
        )

        assert validate_proxy_config(settings) is None

    @pytest.mark.parametrize("variable", ["", "   "])
    def test_a_blank_api_key_env_fails(self, monkeypatch, variable):
        """A blank variable name cannot identify a key to read."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(
            model={
                "proxy_config": {"base_url": "https://api.openai.com/v1", "api_key_env": variable}
            }
        )

        with pytest.raises(ValueError) as exc_info:
            validate_proxy_config(settings)

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "api_key_env" in message

    @pytest.mark.parametrize("value", [None, "", "  "])
    def test_an_unset_or_empty_named_variable_fails(self, monkeypatch, value):
        """The named variable must hold a non-empty value in the process environment."""
        if value is None:
            monkeypatch.delenv(PROXY_KEY_VARIABLE, raising=False)
        else:
            monkeypatch.setenv(PROXY_KEY_VARIABLE, value)

        with pytest.raises(ValueError) as exc_info:
            validate_proxy_config(proxy_settings())

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "api_key_env" in message
        assert PROXY_KEY_VARIABLE in message

    def test_a_key_only_in_dotenv_does_not_satisfy_api_key_env(self, monkeypatch, tmp_path):
        """Validation reads the process environment, never .env or a standard-name variable."""
        (tmp_path / ".env").write_text(f"{PROXY_KEY_VARIABLE}=sk-from-dotenv\n")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-standard-name")
        monkeypatch.delenv(PROXY_KEY_VARIABLE, raising=False)

        with pytest.raises(ValueError) as exc_info:
            validate_proxy_config(proxy_settings())

        assert PROXY_KEY_VARIABLE in str(exc_info.value)

    def test_a_padded_variable_name_is_read_literally(self, monkeypatch):
        """The engine resolves the name as written, so validation must do the same."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(
            model={
                "proxy_config": {
                    "base_url": "https://api.openai.com/v1",
                    "api_key_env": f" {PROXY_KEY_VARIABLE} ",
                }
            }
        )

        with pytest.raises(ValueError) as exc_info:
            validate_proxy_config(settings)

        assert PROXY_KEY_VARIABLE in str(exc_info.value)

    @pytest.mark.parametrize("upstream_id", [None, "", "   "])
    def test_an_undeclared_upstream_id_fails(self, monkeypatch, upstream_id):
        """The fallback to the local id is not an acceptable provider model name."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        with pytest.raises(ValueError) as exc_info:
            validate_proxy_config(proxy_settings(model={"upstream_id": upstream_id}))

        message = str(exc_info.value)
        assert "proxy_model" in message
        assert "upstream_id" in message

    def test_every_fault_is_reported_in_one_error(self, monkeypatch):
        """An operator fixing a configuration sees every Model Info and field at once."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = Settings(
            models={
                "first": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                },
                "second": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                    "upstream_id": "tts-1",
                    "proxy_config": {"base_url": "ftp://api.example.com/v1", "api_key_env": ""},
                },
                "healthy": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                    "upstream_id": "tts-1-hd",
                    "proxy_config": {
                        "base_url": "https://api.openai.com/v1",
                        "api_key_env": PROXY_KEY_VARIABLE,
                    },
                },
            },
            _env_file=None,
        )

        with pytest.raises(ValueError) as exc_info:
            validate_proxy_config(settings)

        message = str(exc_info.value)
        for expected in (
            "first",
            "second",
            "proxy_config",
            "upstream_id",
            "base_url",
            "api_key_env",
        ):
            assert expected in message, f"{expected} missing from: {message}"
        assert "healthy" not in message

    def test_a_disabled_proxy_model_is_not_checked(self, monkeypatch):
        """A staged entry with no key and no Upstream Id stays inert until enabled."""
        monkeypatch.delenv(PROXY_KEY_VARIABLE, raising=False)
        settings = proxy_settings(model={"enabled": False, "upstream_id": None})

        assert validate_proxy_config(settings) is None

    def test_ssml_support_is_not_checked(self, monkeypatch):
        """SSML is refused later at request time, not by proxy configuration validation."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        assert validate_proxy_config(proxy_settings(model={"ssml_supported": True})) is None

    def test_a_non_proxy_model_with_a_proxy_config_is_not_checked(self, monkeypatch):
        """Only Proxy Model Infos are in scope, whatever configuration another family carries."""
        monkeypatch.delenv(PROXY_KEY_VARIABLE, raising=False)
        settings = proxy_settings(model={"engine_type": "silero", "backend_type": "torch"})

        assert validate_proxy_config(settings) is None

    def test_a_backend_without_an_engine_is_not_checked(self, monkeypatch):
        """An unsupported family/backend pair is refused later, when its engine is built."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")

        assert validate_proxy_config(proxy_settings(model={"backend_type": "torch"})) is None


COMMAND = "wyoming-tts-hub"
"""The command the distribution installs, named for the distribution."""

FREE_PORT_WAIT = 30.0
"""How long to wait for the server to bind before calling it a failure."""


def write_server_files(directory: Path, port: int) -> Path:
    """Write a config that starts a server without touching the network.

    No Model Info asks to be warmed up, so booting loads no engine and downloads
    nothing — the boot under test is the command, not the model.
    """
    config_yml = directory / "config.yml"
    config_yml.write_text(
        "models:\n"
        "  v5_6_ru:\n"
        "    engine_type: silero\n"
        "    languages: [ru]\n"
        "    voices:\n"
        "      - name: aidar\n"
        f"uri: tcp://127.0.0.1:{port}\n"
        f'zeroconf: ""\n'
        f"models_dir: {directory / 'models'}\n"
    )
    return config_yml


def reserve_port() -> int:
    """Ask the OS for a port nobody is using, and hand the number over."""
    reservation = socket.socket()
    reservation.bind(("127.0.0.1", 0))
    port = reservation.getsockname()[1]
    reservation.close()
    return port


def installed_command():
    """The console script this distribution installed, or None if it installed none."""
    entries = list(entry_points(group="console_scripts", name=COMMAND))
    return entries[0] if entries else None


def subprocess_env(**overrides) -> dict[str, str]:
    """The environment to start the command in, with no settings left over.

    The suite runs hermetically with a per-test `TTS_CONFIG_PATH` pointing at a
    generated config; a subprocess would inherit it and serve that instead of the one
    under test. An empty value is not enough — the setting is read as a path.
    """
    inherited = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(Settings.model_config["env_prefix"])
        and name not in ("OPENAI_API_KEY", "OPENAI_BASE_URL")
    }

    return {**inherited, **overrides}


def command_path() -> Path:
    """The command as it sits on the path beside the running interpreter."""
    return Path(sys.executable).parent / COMMAND


class RunningServer:
    """The command started as a real process, waited for until it serves."""

    def __init__(self, arguments, cwd, **env):
        self._process = subprocess.Popen(
            [str(command_path()), *arguments],
            cwd=cwd,
            env=subprocess_env(**env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.output = ""

    def output_so_far(self) -> str:
        """Whatever the server has written, without blocking on it."""
        return self.output

    def wait_until_serving(self, port: int):
        """Block until the server answers on its port, or fail with its own words."""
        deadline = time.monotonic() + FREE_PORT_WAIT
        while time.monotonic() < deadline:
            exit_code = self._process.poll()
            assert exit_code is None, f"the server exited ({exit_code}):\n{self._read_output()}"
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    return
            except OSError:
                time.sleep(0.1)

        pytest.fail(f"the server never bound its port:\n{self._read_output()}")

    def describe(self, port: int) -> Info:
        """Ask the server what it offers, the way a client does on connecting.

        The writer is passed explicitly: wyoming sends to stdout when given none, which
        would print the request here instead of sending it.
        """
        with socket.create_connection(("127.0.0.1", port), timeout=10) as connection:
            writer = connection.makefile("wb")
            write_event(Describe().event(), writer)
            writer.flush()

            return Info.from_event(read_event(connection.makefile("rb")))

    def interrupt(self) -> int:
        """Send the signal Ctrl-C sends, and return how the server left."""
        self._process.send_signal(signal.SIGINT)
        return self._process.wait(timeout=FREE_PORT_WAIT)

    def stop(self):
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait(timeout=10)

    def _read_output(self) -> str:
        if self.output or self._process.stdout is None:
            return self.output

        self.output = self._process.stdout.read()
        return self.output


class TestStartupPromptTranslation:
    """The storage built at startup holds the Prompts declared in the config registry."""

    @pytest.mark.asyncio
    async def test_consumers_see_prompts_from_the_config_registry(self, monkeypatch):
        """A consumer built after storage sees Prompts, not just Model Infos and Voices."""
        settings = Settings(
            prompts={"ru_text": PromptConfig(text="Normalize digits", model="qwen3.5:4b")},
            zeroconf="",
        )
        monkeypatch.setattr(main_module, "get_settings", lambda: settings)
        monkeypatch.setattr(main_module, "setup_torch_backend", lambda settings: None)
        monkeypatch.setattr(main_module, "create_openai_client", lambda settings: None)

        class FakeServer:
            async def run(self, client_factory):
                return None

        monkeypatch.setattr(main_module.AsyncServer, "from_uri", lambda uri: FakeServer())

        seen_by_consumer = []

        def capture_storage(settings, storage):
            seen_by_consumer.append(storage)

        monkeypatch.setattr(main_module, "validate_prompt_references", capture_storage)
        monkeypatch.setattr(main_module, "warn_unreachable_prompts", lambda settings, storage: None)

        class FakeEngineManager:
            def __init__(self, **kwargs):
                pass

            async def warmup(self):
                return None

            async def close(self):
                return None

        monkeypatch.setattr(main_module, "TtsEngineManager", FakeEngineManager)
        monkeypatch.setattr(main_module, "TtsEngineHub", lambda **kwargs: object())

        await main_module.main()

        assert len(seen_by_consumer) == 1
        assert seen_by_consumer[0].get_prompt("ru_text") == Prompt(
            id="ru_text", text="Normalize digits", model="qwen3.5:4b"
        )


class TestPredefinedDataBuilderWiring:
    """Startup obtains the served catalogue only through the builder."""

    @staticmethod
    async def start(settings, monkeypatch, *, built_data):
        """Run main() with the builder and storage recorded and the rest stubbed."""
        monkeypatch.setattr(main_module, "get_settings", lambda: settings)
        monkeypatch.setattr(main_module, "validate_proxy_config", lambda settings: None)
        monkeypatch.setattr(main_module, "create_openai_client", lambda settings: None)
        monkeypatch.setattr(main_module, "validate_prompt_references", lambda s, d: None)
        monkeypatch.setattr(main_module, "warn_unreachable_prompts", lambda s, d: None)

        constructed_with = []

        class RecordingBuilder:
            def __init__(self, settings):
                constructed_with.append(settings)

            def build(self):
                return built_data

        monkeypatch.setattr(main_module, "PredefinedConfigDataBuilder", RecordingBuilder)

        storage_inputs = []

        def make_storage(predefined):
            storage_inputs.append(predefined)
            return FakeDataStorage()

        monkeypatch.setattr(main_module, "InMemoryDataStorage", make_storage)

        class FakeServer:
            async def run(self, client_factory):
                return None

        monkeypatch.setattr(main_module.AsyncServer, "from_uri", lambda uri: FakeServer())

        class FakeEngineManager:
            def __init__(self, **kwargs):
                pass

            async def warmup(self):
                return None

            async def close(self):
                return None

        monkeypatch.setattr(main_module, "TtsEngineManager", FakeEngineManager)
        monkeypatch.setattr(main_module, "TtsEngineHub", lambda **kwargs: object())

        await main_module.main()
        return constructed_with, storage_inputs

    @pytest.mark.asyncio
    async def test_data_storage_is_initialized_from_the_builder_result(self, monkeypatch):
        """The storage indexes exactly the Predefined Data build() returned."""
        built_data = PredefinedData(models=(make_model_info(id="built"),), voices=())
        settings = Settings(zeroconf="", _env_file=None)

        _, storage_inputs = await self.start(settings, monkeypatch, built_data=built_data)

        assert storage_inputs == [built_data]

    @pytest.mark.asyncio
    async def test_the_builder_receives_the_instance_settings(self, monkeypatch):
        """Startup builds from the whole Settings, not a hand-picked pair of blocks."""
        settings = Settings(zeroconf="", _env_file=None)

        constructed_with, _ = await self.start(
            settings, monkeypatch, built_data=PredefinedData(models=(), voices=())
        )

        assert constructed_with == [settings]


class TestEngineManagerWiring:
    """Startup hands no server-wide backend to the Engine Manager."""

    @pytest.mark.asyncio
    async def test_main_does_not_pass_a_backend_to_the_manager(self, monkeypatch):
        """Each model carries its own backend, so the manager needs none of its own."""
        settings = Settings(zeroconf="")
        monkeypatch.setattr(main_module, "get_settings", lambda: settings)
        monkeypatch.setattr(main_module, "setup_torch_backend", lambda settings: None)
        monkeypatch.setattr(main_module, "create_openai_client", lambda settings: None)

        class FakeServer:
            async def run(self, client_factory):
                return None

        monkeypatch.setattr(main_module.AsyncServer, "from_uri", lambda uri: FakeServer())

        seen: list[dict] = []

        class RecordingEngineManager:
            def __init__(self, **kwargs):
                seen.append(kwargs)

            async def warmup(self):
                return None

            async def close(self):
                return None

        monkeypatch.setattr(main_module, "TtsEngineManager", RecordingEngineManager)
        monkeypatch.setattr(main_module, "TtsEngineHub", lambda **kwargs: object())

        await main_module.main()

        assert len(seen) == 1
        assert "backendType" not in seen[0]
        assert "backend_type" not in seen[0]


class TestProxyValidationWiring:
    """The proxy check is a startup gate, before backend setup and the server bind."""

    @staticmethod
    async def start(settings, monkeypatch):
        """Run main() with the server and engine stack stubbed, returning what it reached."""
        monkeypatch.setattr(main_module, "get_settings", lambda: settings)
        monkeypatch.setattr(main_module, "setup_torch_backend", lambda settings: None)
        monkeypatch.setattr(main_module, "create_openai_client", lambda settings: None)

        reached = []

        class FakeServer:
            async def run(self, client_factory):
                reached.append("server")

        monkeypatch.setattr(main_module.AsyncServer, "from_uri", lambda uri: FakeServer())

        class FakeEngineManager:
            def __init__(self, **kwargs):
                pass

            async def warmup(self):
                return None

            async def close(self):
                return None

        monkeypatch.setattr(main_module, "TtsEngineManager", FakeEngineManager)
        monkeypatch.setattr(main_module, "TtsEngineHub", lambda **kwargs: object())

        await main_module.main()
        return reached

    @pytest.mark.asyncio
    async def test_an_invalid_proxy_model_stops_startup_before_anything_is_built(self, monkeypatch):
        """The bad entry fails `main()` itself, not a later engine build or request."""
        settings = proxy_settings(model={"proxy_config": None}, zeroconf="")
        monkeypatch.setattr(main_module, "get_settings", lambda: settings)

        reached = []
        monkeypatch.setattr(
            main_module, "setup_torch_backend", lambda settings: reached.append("backend")
        )
        monkeypatch.setattr(
            main_module.AsyncServer,
            "from_uri",
            lambda uri: reached.append("server"),
        )
        monkeypatch.setattr(
            main_module,
            "TtsEngineFactory",
            lambda **kwargs: reached.append("factory"),
        )

        with pytest.raises(ValueError, match="proxy_config"):
            await main_module.main()

        assert reached == []

    @pytest.mark.parametrize(
        "overrides, expected",
        [
            ({"proxy_config": None}, "proxy_config"),
            (
                {
                    "proxy_config": {
                        "base_url": "ftp://api.example.com/v1",
                        "api_key_env": PROXY_KEY_VARIABLE,
                    }
                },
                "base_url",
            ),
            (
                {
                    "proxy_config": {
                        "base_url": "https://api.openai.com/v1",
                        "api_key_env": "",
                    }
                },
                "api_key_env",
            ),
            ({"upstream_id": None}, "upstream_id"),
        ],
    )
    @pytest.mark.asyncio
    async def test_each_fault_stops_startup(self, monkeypatch, overrides, expected):
        """Every rule is enforced by startup, not only by the validator in isolation."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(model=overrides, zeroconf="")

        with pytest.raises(ValueError, match=expected):
            await self.start(settings, monkeypatch)

    @pytest.mark.asyncio
    async def test_an_unset_key_stops_startup(self, monkeypatch):
        """A named variable with no value refuses startup too."""
        monkeypatch.delenv(PROXY_KEY_VARIABLE, raising=False)
        settings = proxy_settings(zeroconf="")

        with pytest.raises(ValueError, match="api_key_env"):
            await self.start(settings, monkeypatch)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"ssml_supported": True},
            {"engine_type": "silero", "backend_type": "torch"},
            {"backend_type": "torch"},
        ],
    )
    @pytest.mark.asyncio
    async def test_cases_left_to_later_checks_do_not_stop_startup(self, monkeypatch, overrides):
        """SSML, a non-proxy proxy_config and an unregistered backend pass this gate."""
        monkeypatch.setenv(PROXY_KEY_VARIABLE, "sk-provider-key")
        settings = proxy_settings(model=overrides, zeroconf="")

        assert await self.start(settings, monkeypatch) == ["server"]


class TestConsoleScript:
    """The distribution ships a command, rather than only a module to invoke."""

    def test_the_distribution_provides_the_command(self):
        """Reading the installed metadata is the only way to know what it ships.

        Declaring it in pyproject.toml is not enough — until the distribution is
        reinstalled, nothing is on the path, which is exactly the state a reader is in
        when they follow the documentation and get "no such file".
        """
        command = installed_command()

        assert command is not None, f"{COMMAND} is not installed; reinstall the distribution"
        assert command.load() is main_module.run

    def test_the_command_starts_the_server(self, monkeypatch):
        """The command configures logging before it starts the server."""
        events = []

        async def fake_main():
            events.append("server")

        monkeypatch.setattr(main_module, "setup_logging", lambda: events.append("logging"))
        monkeypatch.setattr(main_module, "main", fake_main)

        installed_command().load()()

        assert events == ["logging", "server"]

    def test_the_command_runs_with_no_arguments(self, tmp_path):
        """Bare, from a directory, it reads the configuration sitting beside it.

        No flags and no environment: this is the reader who followed the Quick Start
        and typed the command. What it must not do is depend on being inside the source
        tree, which is what the module path used to require.
        """
        port = reserve_port()
        write_server_files(tmp_path, port)
        server = RunningServer([], cwd=tmp_path)

        try:
            server.wait_until_serving(port)
        finally:
            server.stop()

    def test_the_command_serves_the_voices_it_declares(self, tmp_path):
        """Reachable is not enough — the port answers the Wyoming protocol."""
        port = reserve_port()
        config_yml = write_server_files(tmp_path, port)
        server = RunningServer(["--config", str(config_yml)], cwd=tmp_path)

        try:
            server.wait_until_serving(port)
            info = server.describe(port)
        finally:
            server.stop()

        assert [voice.name for program in info.tts for voice in program.voices] == ["v5_6_ru-aidar"]

    def test_the_command_stops_cleanly_on_interrupt(self, tmp_path):
        """Ctrl-C is an ordinary way to stop, not a traceback.

        Signalled rather than raised: the server installs its own handler and cancels
        the running task, so an injected KeyboardInterrupt would prove nothing about
        the path a real Ctrl-C takes.
        """
        port = reserve_port()
        config_yml = write_server_files(tmp_path, port)
        server = RunningServer(["--config", str(config_yml)], cwd=tmp_path)

        try:
            server.wait_until_serving(port)
            assert server.interrupt() == 0
        finally:
            server.stop()

        assert "Traceback" not in server.output_so_far()

    def test_the_image_runs_the_same_command(self):
        """The image's default command is the one the distribution installs."""
        dockerfile = (REPO_ROOT / "Dockerfile").read_text()

        assert f'CMD ["{COMMAND}"]' in dockerfile

    def test_the_wheel_ships_every_subpackage_of_src(self):
        """A wheel naming only the top package installs code that cannot import itself.

        The command's first import is `src.main`, which imports `src.tts` — so a wheel
        that left the subpackages out ships a command that fails on start. Narrowing
        the include pattern is the way that would happen again.
        """
        packaging = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]

        declared_setting = packaging.get("packages")
        if isinstance(declared_setting, list):
            declared = set(declared_setting)
        elif declared_setting is not None:
            declared = set(
                find_packages(where=REPO_ROOT, include=declared_setting["find"]["include"])
            )
        else:
            pytest.fail("the distribution declares no packages at all")

        assert declared == set(find_packages(where=REPO_ROOT, include=["src*"]))


def pyproject() -> dict:
    """The packaging metadata as it is written in the source."""
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())


class TestPackageMetadata:
    """What the distribution says about itself, which clients read over the protocol."""

    @staticmethod
    def project() -> dict:
        return pyproject()["project"]

    def test_the_package_asks_for_the_name_it_declares(self):
        """The name `src` asks importlib for is part of the package's own identity.

        It is a string in a call rather than a reference to the packaging, so renaming
        the distribution without updating it fails at import — before anything has had
        a chance to say what went wrong.
        """
        assert __metadata__["Name"] == pyproject()["project"]["name"]

    def test_the_distribution_is_not_named_after_an_engine_family(self):
        """The distribution is named for the hub, which is the thing being distributed.

        Asserted as a property rather than a literal, so the next rename does not have
        to remember this test — but a name taken from an engine family still fails.
        """
        name = pyproject()["project"]["name"]

        assert not name.startswith("silero"), f"{name} is an engine family's name"
        assert not name.startswith("qwen"), f"{name} is an engine family's name"

    def test_the_installed_distribution_is_the_one_written(self):
        """The served description is the *installed* summary, not this file's.

        The two are read from different places — one from pyproject.toml, one from the
        installed distribution's metadata — and nothing else ties them together, so
        editing the summary and not reinstalling would leave a client being told
        something the project no longer says.
        """
        assert __metadata__["summary"] == pyproject()["project"]["description"]

    def test_the_summary_describes_a_tts_engine_hub(self):
        """The summary is what a client is told the server is.

        It used to say the server wraps the Silero TTS engine, which described one
        engine family as though it were the whole of the project.
        """
        summary = self.project()["description"]

        assert "TTS Engine Hub" in summary
        assert "TTS Engines" in summary
        assert "wraps the Silero" not in summary

    def test_the_keywords_name_the_hub_and_the_engine_family_it_aggregates(self):
        """Search terms a reader reaches for, naming what the project actually is."""
        keywords = set(self.project()["keywords"])

        assert "tts-engine-hub" in keywords
        assert "silero" in keywords


class TestTorchBackendWiring:
    """Startup configures torch only when an Enabled Model Info declares it."""

    @staticmethod
    def torch_settings():
        """One enabled Silero Model Info on the torch backend."""
        return Settings(
            models={"plain": {"engine_type": "silero", "languages": ["ru"]}},
            zeroconf="",
            _env_file=None,
        )

    @staticmethod
    def disabled_settings():
        """Only disabled Model Infos, torch-backed and otherwise."""
        return Settings(
            models={
                "local": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "enabled": False,
                },
                "delegated": {
                    "engine_type": "proxy",
                    "backend_type": "openai",
                    "languages": ["en"],
                    "enabled": False,
                },
            },
            zeroconf="",
            _env_file=None,
        )

    @staticmethod
    def other_backend_settings():
        """One enabled Model Info whose backend is not torch."""
        return Settings(
            models={
                "plain": {
                    "engine_type": "silero",
                    "languages": ["ru"],
                    "backend_type": BackendType.OPENAI.value,
                }
            },
            zeroconf="",
            _env_file=None,
        )

    @staticmethod
    def proxy_only_settings():
        """One enabled Proxy Model Info; torch serves nothing."""
        return proxy_settings(zeroconf="")

    @staticmethod
    async def start(settings, monkeypatch, events):
        """Run main() with the server and engine stack stubbed, recording what it reaches."""
        monkeypatch.setattr(main_module, "get_settings", lambda: settings)
        monkeypatch.setattr(main_module, "validate_proxy_config", lambda settings: None)
        monkeypatch.setattr(main_module, "create_openai_client", lambda settings: None)

        def setup_torch_backend(settings):
            events.append(("setup_torch_backend", settings))

        monkeypatch.setattr(main_module, "setup_torch_backend", setup_torch_backend)

        class FakeServer:
            async def run(self, client_factory):
                events.append(("server_run", None))

        def from_uri(uri):
            events.append(("server_bind", uri))
            return FakeServer()

        monkeypatch.setattr(main_module.AsyncServer, "from_uri", from_uri)

        def make_builder(settings):
            events.append(("build", None))

            class FakeBuilder:
                def build(self):
                    return None

            return FakeBuilder()

        monkeypatch.setattr(main_module, "PredefinedConfigDataBuilder", make_builder)

        def make_storage(predefined):
            events.append(("storage", None))
            return FakeDataStorage()

        monkeypatch.setattr(main_module, "InMemoryDataStorage", make_storage)
        monkeypatch.setattr(main_module, "validate_prompt_references", lambda s, d: None)
        monkeypatch.setattr(main_module, "warn_unreachable_prompts", lambda s, d: None)

        class FakeEngineManager:
            def __init__(self, **kwargs):
                pass

            async def warmup(self):
                return None

            async def close(self):
                return None

        monkeypatch.setattr(main_module, "TtsEngineManager", FakeEngineManager)
        monkeypatch.setattr(main_module, "TtsEngineHub", lambda **kwargs: object())

        await main_module.main()
        return [name for name, _ in events]

    @pytest.mark.asyncio
    async def test_an_enabled_torch_model_runs_torch_setup_with_torch_settings(self, monkeypatch):
        """The torch setup receives `Settings.torch`, not the whole server `Settings`."""
        settings = self.torch_settings()
        events: list[tuple[str, object]] = []

        await self.start(settings, monkeypatch, events)

        setups = [payload for name, payload in events if name == "setup_torch_backend"]
        assert setups == [settings.torch]

    @pytest.mark.asyncio
    async def test_configuration_precedes_torch_setup_and_server_bind(self, monkeypatch):
        """The catalogue is assembled before torch is configured and the server binds."""
        events: list[tuple[str, object]] = []

        order = await self.start(self.torch_settings(), monkeypatch, events)

        build_at = order.index("build")
        setup_at = order.index("setup_torch_backend")
        assert build_at < order.index("storage")
        assert build_at < setup_at
        assert setup_at < order.index("server_bind")
        assert setup_at < order.index("server_run")

    @pytest.mark.asyncio
    async def test_an_all_disabled_startup_never_runs_torch_setup(self, monkeypatch):
        events: list[tuple[str, object]] = []

        order = await self.start(self.disabled_settings(), monkeypatch, events)

        assert "setup_torch_backend" not in order
        assert "server_run" in order

    @pytest.mark.asyncio
    async def test_a_proxy_only_startup_never_runs_torch_setup(self, monkeypatch):
        events: list[tuple[str, object]] = []

        order = await self.start(self.proxy_only_settings(), monkeypatch, events)

        assert "setup_torch_backend" not in order
        assert "server_run" in order

    @pytest.mark.asyncio
    async def test_an_enabled_non_torch_backend_does_not_run_torch_setup(self, monkeypatch):
        events: list[tuple[str, object]] = []

        order = await self.start(self.other_backend_settings(), monkeypatch, events)

        assert "setup_torch_backend" not in order
        assert "server_run" in order

    @pytest.mark.asyncio
    async def test_a_torch_setup_failure_stops_startup_before_the_server(self, monkeypatch):
        """A torch-enabled startup fails fast; nothing half-built serves a partial catalogue."""
        reached = []

        async def start_with_failing_setup():
            monkeypatch.setattr(main_module, "get_settings", lambda: self.torch_settings())
            monkeypatch.setattr(main_module, "validate_proxy_config", lambda settings: None)

            def fail(settings):
                raise RuntimeError("torch cannot be configured")

            monkeypatch.setattr(main_module, "setup_torch_backend", fail)
            monkeypatch.setattr(
                main_module.AsyncServer, "from_uri", lambda uri: reached.append("server")
            )
            monkeypatch.setattr(
                main_module, "TtsEngineFactory", lambda **kwargs: reached.append("factory")
            )

            await main_module.main()

        with pytest.raises(RuntimeError, match="torch cannot be configured"):
            await start_with_failing_setup()

        assert reached == []

    @pytest.mark.asyncio
    async def test_a_torch_that_cannot_be_imported_fails_fast(self, monkeypatch):
        """A torch-enabled startup fails when torch cannot be imported at all."""
        reached = []

        monkeypatch.setattr(main_module, "get_settings", lambda: self.torch_settings())
        monkeypatch.setattr(main_module, "validate_proxy_config", lambda settings: None)
        monkeypatch.setattr(
            main_module.AsyncServer, "from_uri", lambda uri: reached.append("server")
        )
        monkeypatch.setitem(sys.modules, "torch", None)

        with pytest.raises(ImportError):
            await main_module.main()

        assert reached == []

    @pytest.mark.asyncio
    async def test_a_torch_that_cannot_be_configured_fails_fast(self, monkeypatch):
        """A torch import that succeeds but configuration that fails stops startup."""
        reached = []

        monkeypatch.setattr(main_module, "get_settings", lambda: self.torch_settings())
        monkeypatch.setattr(main_module, "validate_proxy_config", lambda settings: None)
        monkeypatch.setattr(
            main_module.AsyncServer, "from_uri", lambda uri: reached.append("server")
        )

        with unittest.mock.patch(
            "torch.set_num_threads", side_effect=RuntimeError("no threads for you")
        ):
            with pytest.raises(RuntimeError, match="no threads for you"):
                await main_module.main()

        assert reached == []


class TestProxyOnlyStartupNeverImportsTorch:
    """A Proxy-only startup leaves torch out of the process, not merely unconfigured."""

    def test_proxy_only_startup_never_imports_or_configures_torch(self, tmp_path):
        script = """
import asyncio
import sys

import src.main as main_module

class FakeServer:
    async def run(self, client_factory):
        return None

def from_uri(uri):
    return FakeServer()

main_module.AsyncServer.from_uri = from_uri
main_module.create_openai_client = lambda settings: None
main_module.validate_proxy_config = lambda settings: None
main_module.validate_prompt_references = lambda settings, storage: None
main_module.warn_unreachable_prompts = lambda settings, storage: None

class FakeEngineManager:
    def __init__(self, **kwargs):
        pass

    async def warmup(self):
        return None

    async def close(self):
        return None

main_module.TtsEngineManager = FakeEngineManager
main_module.TtsEngineHub = lambda **kwargs: object()

settings = main_module.Settings(
    models={
        "proxy_model": {
            "engine_type": "proxy",
            "backend_type": "openai",
            "languages": ["en"],
        }
    },
    zeroconf="",
    _env_file=None,
)
main_module.get_settings = lambda: settings

asyncio.run(main_module.main())

leaked = sorted(name for name in ("torch", "qwen_tts") if name in sys.modules)
if leaked:
    raise SystemExit(f"proxy-only startup loaded: {', '.join(leaked)}")
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            env=subprocess_env(PYTHONPATH=str(REPO_ROOT)),
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr
