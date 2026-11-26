import re
from pathlib import Path

import pytest
import yaml

from src.config import ModelConfig, Settings, VoiceConfig
from src.tts.data_storage import InMemoryDataStorage
from src.tts.models import BackendType, EngineType, ModelInfo, NormalizationType, TextFormat, Voice
from tests.helpers import storage_for_models

REPO_ROOT = Path(__file__).resolve().parent.parent
README = REPO_ROOT / "README.md"
DOCKERFILE = REPO_ROOT / "Dockerfile"
CONFIG_YML = REPO_ROOT / "config.yml"
GLOSSARY = REPO_ROOT / "GLOSSARY.md"

SILERO_RU_MODEL = "silero_ru"
SILERO_RU_UPSTREAM = "v5_6_ru"
SILERO_EN_MODEL = "silero_en"
SILERO_EN_UPSTREAM = "v3_en"

SILERO_UPSTREAM_IDS = {
    SILERO_RU_MODEL: SILERO_RU_UPSTREAM,
    SILERO_EN_MODEL: SILERO_EN_UPSTREAM,
}

QWEN_BASE_MODEL = "qwen3_base"
QWEN_BASE_UPSTREAM = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
QWEN_BASE_VOICE = "bandit"
"""The cloning Voice the shipped data file declares for the Base checkpoint."""
QWEN_CUSTOM_VOICE_MODEL = "qwen3_custom_voice"
QWEN_CUSTOM_VOICE_UPSTREAM = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

VOICE_PROFILES_DIR = Path("data") / "voice_profiles"
"""The directory Reference Audio ships under."""

MODELS_DIR = "models"
"""The directory the server caches models under, as the documentation names it."""

PROJECT_NAME = "wyoming-tts-hub"
"""The distribution, command and image tag, which the documentation must agree with."""

PROJECT_URL = f"https://github.com/dkindev/{PROJECT_NAME}"
"""Where the project lives, as the README documents it."""

COMMAND = PROJECT_NAME
"""The console script, which the distribution installs under its own name."""

IMAGE_TAG = PROJECT_NAME
"""The Docker image tag the README documents building and running."""

IMAGE_WORKDIR = "/app"
"""The directory the image runs in, which relative paths resolve against."""

# The form a Voice's id takes: the Model Info's id, then the Voice's name.
VOICE_ID_FORM = "<model id>-<voice name>"


def yaml_examples(text: str) -> list[str]:
    """Every fenced yaml block in a document, in the order they appear."""
    return [block.strip() for block in re.findall(r"```yaml\n(.*?)```", text, re.DOTALL)]


RETIRED_MODEL_SETTINGS = ("active_models", "warmup_models", "warmup_voices", "allowlist")
"""The settings config.yml replaced; no glossary term may cite them."""


def glossary_entry(term: str) -> str:
    """One **Term**: entry from the glossary, up to the next term."""
    glossary = GLOSSARY.read_text()
    assert f"**{term}**:" in glossary, f"no glossary entry for {term}"
    remainder = glossary.split(f"**{term}**:", 1)[1]

    return re.split(r"\n\*\*[^*]+\*\*:", remainder, maxsplit=1)[0]


def flat_glossary_entry(term: str) -> str:
    """One glossary entry as a single line, so phrases across wrapped lines are found."""
    return " ".join(glossary_entry(term).split())


def glossary_relationships() -> str:
    """The Relationships section as a single line."""
    return " ".join(GLOSSARY.read_text().split("## Relationships", 1)[1].split())


def documented_fields(heading: str) -> set[str]:
    """The field names in the first column of the table under a heading.

    Tables are half the documentation surface an example cannot cover, so the names
    they claim are checked against the shapes the code has.
    """
    section = README.read_text().split(f"### {heading}", 1)[1].split("\n###", 1)[0]
    fields = set()

    for line in section.splitlines():
        if not line.startswith("| `"):
            continue

        name = line.split("|")[1].strip().strip("`")
        if name and name != "Field":
            fields.add(name)

    return fields


def main_models_example() -> str:
    """The example introducing models and their voices, as opposed to a later override."""
    return next(e for e in yaml_examples(README.read_text()) if "voices" in e)


def normalization_example() -> str:
    return next(e for e in yaml_examples(README.read_text()) if "normalization" in e)


def qwen_models_example() -> str:
    """The example showing both Qwen3-TTS checkpoint families."""
    return next(e for e in yaml_examples(README.read_text()) if "engine_type: qwen3" in e)


def models_intro() -> str:
    """The Models reference before its engine-family subsections."""
    return README.read_text().split("### Models", 1)[1].split("\n#### ", 1)[0]


def voices_section() -> str:
    """The Voices reference before its normalization subsection."""
    return README.read_text().split("### Voices", 1)[1].split("\n#### ", 1)[0]


def engine_families_section() -> str:
    """The subsection that names the engine families and the backend they use."""
    return README.read_text().split("#### TTS Engine families", 1)[1].split("\n####", 1)[0]


def connecting_section() -> str:
    """The Connecting a client subsection, up to the next top-level section."""
    return README.read_text().split("### Connecting a client", 1)[1].split("\n## ", 1)[0]


def load_example(
    monkeypatch,
    tmp_path: Path,
    example: str,
    index: int,
    *,
    enable_models: bool = False,
) -> InMemoryDataStorage:
    """Load a documented example the way the server loads config.yml.

    A Model Info the example leaves disabled is never served, so a test checking the
    shape an example declares turns every entry on first with `enable_models`.
    """
    if enable_models:
        written = yaml.safe_load(example)
        for model in written.get("models", {}).values():
            model["enabled"] = True
        example = yaml.safe_dump(written)

    path = tmp_path / f"readme-example-{index}.yml"
    path.write_text(example)
    monkeypatch.setenv("TTS_CONFIG_PATH", str(path))

    settings = Settings()
    return storage_for_models(settings.models)


def shipped_models() -> dict:
    """The `models` block of the config.yml that ships."""
    return yaml.safe_load(CONFIG_YML.read_text())["models"]


def shipped_storage() -> InMemoryDataStorage:
    """The Models and Voices a fresh boot of the shipped config serves."""
    return storage_for_models(shipped_models())


def assert_qwen_families(storage: InMemoryDataStorage) -> None:
    """Both Qwen3-TTS families load under their local ids with their upstream artifacts."""
    base = storage.get_model_info(QWEN_BASE_MODEL)
    assert base is not None and base.engine_type is EngineType.QWEN3
    assert base.upstream_id == QWEN_BASE_UPSTREAM
    base_voice = storage.get_voice(f"{QWEN_BASE_MODEL}-bandit")
    assert base_voice is not None and base_voice.ref_audio and base_voice.ref_text

    custom = storage.get_model_info(QWEN_CUSTOM_VOICE_MODEL)
    assert custom is not None and custom.engine_type is EngineType.QWEN3
    assert custom.upstream_id == QWEN_CUSTOM_VOICE_UPSTREAM
    custom_voice = storage.get_voice(f"{QWEN_CUSTOM_VOICE_MODEL}-ryan")
    assert custom_voice is not None and custom_voice.speaker == "Ryan"
    assert custom_voice.instruct


def declared_model_ids() -> list[str]:
    """Every model id the shipped config declares."""
    return list(shipped_models())


class TestEveryExampleLoads:
    def test_the_readme_documents_at_least_one_model_and_voice(self):
        """Guard against the checks below passing because no example was found."""
        assert len(yaml_examples(README.read_text())) >= 2

    @pytest.mark.parametrize("index", range(len(yaml_examples(README.read_text()))))
    def test_an_example_written_as_shown_loads(self, monkeypatch, tmp_path, index):
        """An example the reader copies must survive being read as written.

        A shape the server does not read is dropped in silence, so the only way a reader
        finds out is by getting audio that does not match what they wrote.
        """
        example = yaml_examples(README.read_text())[index]
        written = yaml.safe_load(example).get("models") or {}

        storage = load_example(monkeypatch, tmp_path, example, index)

        served = [data for data in written.values() if data.get("enabled", True)]
        assert (
            storage.get_voices() or not served
        ), "the example wrote enabled models, so it should yield the voices of them"


class TestWhatTheExamplesDeclare:
    def test_the_models_and_voices_come_back_as_written(self, monkeypatch, tmp_path):
        """Every model and voice in the main example is served under the id the code derives."""
        example = main_models_example()
        written = yaml.safe_load(example).get("models", {})
        storage = load_example(monkeypatch, tmp_path, example, 0)

        for model_id, model_data in written.items():
            model_info = storage.get_model_info(model_id)
            assert model_info is not None, f"{model_id} was not served at all"
            assert model_info.languages == tuple(model_data["languages"])

            for voice_data in model_data.get("voices", []):
                voice = storage.get_voice(f"{model_id}-{voice_data['name']}")
                assert voice is not None, f"{model_id}-{voice_data['name']} was dropped"
                assert voice.name == voice_data["name"]

    def test_a_voice_id_is_the_model_id_and_the_voice_name(self, monkeypatch, tmp_path):
        """The id a reader is told to expect is the one the code derives."""
        storage = load_example(monkeypatch, tmp_path, main_models_example(), 0)

        for voice in storage.get_voices():
            assert voice.id == f"{voice.model_id}-{voice.name}"

    def test_the_documented_silero_ids_map_to_their_upstream_artifacts(self, monkeypatch, tmp_path):
        """Each local id is served as itself while its checkpoint keeps its upstream name."""
        storage = load_example(monkeypatch, tmp_path, main_models_example(), 0)

        for model_id, upstream_id in SILERO_UPSTREAM_IDS.items():
            model_info = storage.get_model_info(model_id)
            assert model_info is not None, f"{model_id} was not served at all"
            assert model_info.upstream_id == upstream_id

    def test_the_documented_id_form_is_the_one_derived(self):
        """The prose must state the same form the code builds, or the reader is misled."""
        assert f"`{VOICE_ID_FORM}`" in README.read_text()
        assert "ru_RU-silero_ru-aidar" not in README.read_text()

    def test_a_voice_normalization_example_is_read_as_written(self, monkeypatch, tmp_path):
        """An override is read for the Voice, Language and Text Format it names."""
        example = normalization_example()
        written = yaml.safe_load(example)["models"][SILERO_RU_MODEL]["voices"][0]["normalization"]
        storage = load_example(monkeypatch, tmp_path, example, 1)

        for language, formats in written.items():
            for text_format, declared in formats.items():
                override = storage.get_voice_normalization(
                    f"{SILERO_RU_MODEL}-aidar", TextFormat(text_format), language
                )

                assert (
                    override is not None
                ), f"the normalization for {language}/{text_format} was not read at all"
                assert override.type.value == declared["type"]
                assert override.enabled is declared["enabled"]

    def test_a_documented_prompt_is_read(self):
        """A prompt the example references has to be there, or the reference is a lie.

        The Voice's `prompt_id` names an entry in config.yml's prompt registry —
        nothing in the data file the example is loaded from carries one.
        """
        example = normalization_example()
        written = yaml.safe_load(example)
        declared = written["models"][SILERO_RU_MODEL]["voices"][0]["normalization"]
        prompt_id = declared["ru"]["text"]["prompt_id"]
        registry = yaml.safe_load(CONFIG_YML.read_text())["prompts"]

        assert prompt_id in registry, f"{prompt_id} is not in the config.yml prompt registry"

    def test_the_only_normalization_example_names_the_shipped_prompt(self):
        """One example shows the override; the registry itself stays in config.yml."""
        examples = yaml_examples(README.read_text())
        normalization_examples = [e for e in examples if "normalization" in e]

        assert len(normalization_examples) == 1
        assert "prompt_id: ru_text" in normalization_examples[0]
        assert not any("prompts:" in e for e in examples)
        assert "The `ru_text` prompt ships in `config.yml`." in README.read_text()


class TestPromptRegistryDocumentation:
    """The README says where prompts live and how a request reaches one."""

    @staticmethod
    def prompts_section() -> str:
        """The `### Prompts` section of the README, up to the next heading."""
        return README.read_text().split("### Prompts", 1)[1].split("\n###", 1)[0]

    def test_the_section_says_the_registry_lives_in_config_yml(self):
        """A reader looking for the registry must be sent to the file that holds it."""
        section = self.prompts_section()

        assert "config.yml" in section
        assert "prompt id" in section or "keyed by" in section

    def test_the_section_documents_both_id_references(self):
        """Both homes of a reference name an id from the one registry."""
        section = self.prompts_section()

        assert "normalization.text.prompts" in section, "the Language-level reference is missing"
        assert "prompt_id" in section, "the Voice-level reference is missing"

    def test_the_section_says_what_happens_when_nothing_resolves(self):
        """Only served references are validated; only openai needs a prompt to normalize."""
        section = " ".join(self.prompts_section().split())

        assert "fails startup" in section
        assert "Enabled Model Info" in section
        assert "instance serves" in section
        assert "disabled Model Info is not validated" in section
        assert "normalization off" in section
        assert "`openai` Text Normalization" in section
        assert "`simple` Text Normalization" in section
        assert "still runs" in section


class TestPromptGlossary:
    """The glossary defines a Prompt as domain vocabulary, not a config lookup."""

    def test_the_entry_defines_a_reusable_instruction_referenced_by_id(self):
        entry = flat_glossary_entry("Prompt")

        assert "reusable instruction" in entry
        assert "LLM-based **Text Normalization**" in entry
        assert "referenced by id" in entry

    def test_the_entry_names_no_config_file_registry_or_retrieval(self):
        """Where the registry lives is configuration, not domain vocabulary."""
        entry = flat_glossary_entry("Prompt")

        assert "config.yml" not in entry
        assert "registry" not in entry
        assert "keyed by" not in entry
        assert "retrieved by id" not in entry

    def test_the_relationships_keep_the_precedence_rule_without_the_registry(self):
        relationships = glossary_relationships()

        assert "VoiceNormalizations" in relationships
        assert "takes precedence" in relationships
        assert "server-wide per-**Language** default" in relationships
        assert "registry" not in relationships
        assert "config.yml" not in relationships

    def test_both_entries_keep_the_llm_prompt_and_voice_prompt_distinction(self):
        """Recording retrieval must not blur the LLM Prompt with the Voice Prompt."""
        assert "unrelated to a **Voice Prompt**" in flat_glossary_entry("Prompt")

        voice_prompt = flat_glossary_entry("Voice Prompt")
        assert "**Reference Audio**" in voice_prompt
        assert "not an LLM **Prompt**" in voice_prompt
        assert "carries no instruction text" in voice_prompt

    def test_no_storage_class_name_creeps_into_the_prompt_wording(self):
        """The retrieval seam is described in domain terms, not implementation names."""
        assert "DataStorage" not in flat_glossary_entry("Prompt")
        assert "DataStorage" not in glossary_relationships()


class TestRewiredGlossary:
    """The glossary describes the domain, not the settings that select it."""

    def test_the_served_model_term_is_defined_by_serving_not_a_field(self):
        glossary = GLOSSARY.read_text()
        entry = flat_glossary_entry("Enabled Model Info")

        assert "**Enabled Model Info**:" in glossary
        assert "**Active Model Info**:" not in glossary
        assert "serves" in entry
        assert "`enabled`" not in entry

    def test_no_term_is_defined_by_a_deleted_setting(self):
        definitions = GLOSSARY.read_text().split("## Relationships", 1)[0]

        for retired in RETIRED_MODEL_SETTINGS:
            assert retired not in definitions, f"a term still cites the deleted {retired}"

    def test_relationships_name_the_enabled_model_info_and_no_deleted_lists(self):
        relationships = GLOSSARY.read_text().split("## Relationships", 1)[1]

        assert "**Enabled Model Info**" in relationships
        assert "**Active Model Info**" not in relationships
        for retired in RETIRED_MODEL_SETTINGS:
            assert retired not in relationships

    def test_no_definition_names_a_setting_config_file_or_path(self):
        """A glossary definition says what a term is, not where its setting lives."""
        definitions = GLOSSARY.read_text().split("## Relationships", 1)[0]
        banned = (
            "`engine_type`",
            "`ssml_supported`",
            "`language_auto_detected`",
            "`enabled`",
            "`warmup`",
            "`max_voice_prompts`",
            "config.yml",
            "registry",
            "keyed by",
            "retrieved by id",
            "data/voice_profiles/",
        )

        for token in banned:
            assert token not in definitions, f"a definition still names {token}"

    def test_relationships_name_no_middleware_or_reverse_order(self):
        """Pipeline order is domain language; middleware order is implementation detail."""
        relationships = glossary_relationships()

        assert "middleware" not in relationships
        assert "reverse order" not in relationships

    def test_voice_prompt_warmup_is_title_cased_and_names_no_flag(self):
        entry = flat_glossary_entry("Voice Prompt Warm-up")

        assert "`warmup`" not in entry
        assert "warm-up list" not in entry
        assert "**Reference Audio**" in entry

    def test_upstream_id_keeps_the_local_id_identity_without_naming_flags(self):
        entry = flat_glossary_entry("Upstream Id")

        assert "may differ from the local id" in entry
        assert "an absent Upstream Id means the local id is used" in entry
        assert "clients address the **Model Info** by that local id" in entry
        assert "`enabled`" not in entry
        assert "`warmup`" not in entry
        for retired in RETIRED_MODEL_SETTINGS:
            assert retired not in entry

    def test_the_prompt_entry_names_both_references_without_the_registry(self):
        entry = flat_glossary_entry("Prompt")

        assert "per-**Language**" in entry
        assert "**VoiceNormalization**" in entry
        assert "registry" not in entry

    def test_reference_audio_carries_no_path_and_keeps_its_role(self):
        glossary = GLOSSARY.read_text()
        entry = flat_glossary_entry("Reference Audio")

        assert "data/voice_profiles/" not in entry
        assert "**Voice Profile**" not in glossary
        assert "**Voice Prompt**" in entry
        assert "not audio that is played back" in entry


class TestQwenDocumentation:
    def test_the_readme_no_longer_calls_silero_the_only_implemented_engine(self):
        """A reader must not be told Qwen3-TTS is unavailable when it is served."""
        readme = " ".join(README.read_text().split())

        assert "The Silero TTS Engine is the one implemented today" not in readme
        assert (
            "[Silero](https://github.com/snakers4/silero-models) and [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)"
            in readme
        )

    def test_the_readme_names_both_supported_qwen_checkpoint_families(self):
        """The Qwen section names Base and CustomVoice, not just the engine family."""
        section = README.read_text().split("#### Qwen3-TTS", 1)[1].split("\n####", 1)[0]

        assert "**Base**" in section
        assert "**CustomVoice**" in section

    def test_the_example_declares_a_base_clone_and_a_custom_voice_speaker(
        self, monkeypatch, tmp_path
    ):
        """The families survive loading with the fields each needs from a Voice."""
        storage = load_example(monkeypatch, tmp_path, qwen_models_example(), 0, enable_models=True)

        assert_qwen_families(storage)

    def test_the_example_shows_an_optional_revision_pin(self, monkeypatch, tmp_path):
        """A declared revision reaches the Model Info, and the field is documented."""
        storage = load_example(monkeypatch, tmp_path, qwen_models_example(), 0, enable_models=True)

        base = storage.get_model_info(QWEN_BASE_MODEL)

        assert base is not None and base.revision
        assert "revision" in documented_fields("Models")

    def test_the_readme_says_where_checkpoints_are_cached(self):
        """The operator is told the directory whose mount preserves the download."""
        readme = README.read_text()

        assert "`<models_dir>/qwen3/<upstream id>`" in readme
        assert "models/qwen3/Qwen/Qwen3-TTS-12Hz-1.7B-Base" in readme

    def test_the_readme_documents_the_dialect_speakers_and_automatic_detection(self):
        """The caveat must be stated, not merely the speaker names and 'automatic'."""
        readme = " ".join(README.read_text().split())

        assert "Dylan" in readme and "Eric" in readme
        assert "automatic-detection mode" in readme
        assert "language_auto_detected: true" in readme


class TestShippedSileroExample:
    def test_the_shipped_ids_map_to_their_upstream_artifacts(self):
        """The config serves local ids while fetching the old upstream names."""
        storage = shipped_storage()

        for model_id, upstream_id in SILERO_UPSTREAM_IDS.items():
            model_info = storage.get_model_info(model_id)
            assert model_info is not None, f"{model_id} was not served at all"
            assert model_info.upstream_id == upstream_id


class TestConnectingSectionSingleHome:
    """The client-facing view states each discovery fact once, here."""

    def test_languages_from_the_model_info_are_stated_once(self):
        """A client learns Languages from discovery, not from a Voice's own fields."""
        readme = " ".join(README.read_text().split())
        connecting = " ".join(connecting_section().split())
        voices = " ".join(voices_section().split())
        intro = " ".join(models_intro().split())

        assert "come from the Model Info, not the Voice" in connecting
        assert readme.count("come from the Model Info, not the Voice") == 1
        assert "come from the Model Info" not in voices
        assert "come from the Model Info" not in intro

    def test_enabled_only_discovery_is_stated_once(self):
        """Only Enabled Model Infos are offered; the cost of disabling is config detail."""
        readme = " ".join(README.read_text().split())
        connecting = " ".join(connecting_section().split())
        voices = " ".join(voices_section().split())

        assert "Only Enabled Model Infos are offered" in connecting
        assert readme.count("Only Enabled Model Infos are offered") == 1
        assert "contributes no Voices at all" in connecting
        assert readme.count("contributes no Voices at all") == 1
        assert "advertis" not in voices
        assert "contributes no Voices" not in voices

    def test_zeroconf_and_error_detail_stay_in_the_connecting_section(self):
        """Discovery transport and error verbosity belong to the client-facing view."""
        section = " ".join(connecting_section().split())

        assert "zeroconf" in section
        assert "`wyoming-tts-hub`" in section
        assert "Set `zeroconf` to an empty string to turn it off" in section
        assert "`env_type` is `development`" in section
        assert "`production`" in section
        assert "Internal Server Error" in section

    def test_the_prose_names_glossary_terms_and_keeps_the_tested_headings(self):
        """A client reads about a Voice on a Model Info, under the existing headings."""
        section = " ".join(connecting_section().split())

        assert "A **Voice**'s id is" in section
        assert "**Model Info**" in section
        assert "### Models" in README.read_text()
        assert "### Voices" in README.read_text()


class TestVoicesSectionSingleHome:
    """The Voices reference states each fact once, in the one home that keeps it."""

    def test_the_voice_id_form_lives_only_in_the_connecting_section(self):
        """The id form is shown where a client meets it, not beside the Voice fields."""
        section = " ".join(voices_section().split())
        connecting = " ".join(connecting_section().split())

        assert f"`{VOICE_ID_FORM}`" not in section
        assert "voice id" not in section
        assert connecting.count(f"`{VOICE_ID_FORM}`") == 1
        assert README.read_text().count(f"`{VOICE_ID_FORM}`") == 1

    def test_the_speaker_default_is_not_repeated_in_prose(self):
        """The row carries the default; the prose does not restate it."""
        row = next(
            line for line in README.read_text().splitlines() if line.startswith("| `speaker`")
        )

        assert "the voice name" in row
        assert "An absent `speaker` defaults" not in README.read_text()


class TestModelsSectionSingleHome:
    """The Models reference states each fact once, in the one home that keeps it."""

    def test_the_enabled_staging_rationale_is_stated_once(self):
        """A disabled Model Info is explained in one paragraph, with what it costs."""
        intro = " ".join(models_intro().split())

        assert intro.count("no engine load and no download") == 1
        assert "enabled: false" in intro
        assert "no Voice, no Language" not in intro

    def test_the_warmup_paragraph_names_the_max_models_bound_once(self):
        """Warm-up is explained once, with the cap on how many Model Infos it preloads."""
        intro = " ".join(models_intro().split())

        assert intro.count("`max_models`") == 1
        assert "preloads an enabled Model Info at startup" in intro

    def test_the_upstream_id_fallback_is_stated_once(self):
        """The fallback and the local id's identity live in the Models reference only."""
        readme = " ".join(README.read_text().split())
        intro = " ".join(models_intro().split())

        assert readme.count("falls back to the Model Info's local `id`") == 1
        assert "falls back to the Model Info's local `id`" in intro
        assert readme.count("`enabled`, `warmup`, logs") == 1
        assert "`enabled`, `warmup`, logs" in intro

    def test_the_models_table_documents_every_field_the_code_reads(self):
        """The table is the only field reference, so it must miss no key a model reads."""
        documented = documented_fields("Models")

        assert documented == set(ModelConfig.model_fields)

    def test_the_models_table_documents_the_backend_field(self):
        """A model's backend is a field an operator can write, so the table names it."""
        assert "backend_type" in documented_fields("Models")

    def test_the_engine_family_section_says_a_backend_is_declared_per_model(self):
        """A reader learns where the backend is written and what an omitted one means."""
        section = " ".join(engine_families_section().split())

        assert "`backend_type`" in section
        assert "model's own entry" in section
        assert "an absent value means `torch`" in section

    def test_the_openai_backend_executes_the_proxy_family(self):
        """A family and the backend that executes it are two separate declarations."""
        section = " ".join(engine_families_section().split())

        assert "`proxy` family" in section
        assert "`openai` backend" in section
        assert "delegates synthesis" in section
        assert "no engine is registered" not in section

    def test_the_documented_examples_still_run_on_torch(self, monkeypatch, tmp_path):
        """With no backend declared, the Silero and Qwen3 examples keep their behaviour."""
        for model_id, model_data in yaml.safe_load(main_models_example())["models"].items():
            assert "backend_type" not in model_data, f"{model_id} declares a backend"
        for model_id, model_data in yaml.safe_load(qwen_models_example())["models"].items():
            assert "backend_type" not in model_data, f"{model_id} declares a backend"

        main_storage = load_example(monkeypatch, tmp_path, main_models_example(), 0)
        qwen_storage = load_example(monkeypatch, tmp_path, qwen_models_example(), 1)

        assert all(
            model.backend_type is BackendType.TORCH
            for model in (*main_storage.get_model_infos(), *qwen_storage.get_model_infos())
        )

    def test_the_proxy_family_is_documented_as_implemented(self):
        """A reader is not told one of the shipped families is still a stub."""
        readme = " ".join(README.read_text().split())
        section = " ".join(engine_families_section().split())

        assert "The `proxy` family is implemented on the `openai` backend" in section
        assert readme.count("implemented on the `openai` backend") == 1
        assert "declared but not implemented" not in readme

    def test_the_engine_family_subsection_is_the_only_home_for_the_backend(self):
        """The introduction no longer repeats which families the `torch` backend serves."""
        readme = " ".join(README.read_text().split())
        section = " ".join(engine_families_section().split())

        assert "`silero` and `qwen3` are implemented on the `torch` backend" in section
        assert readme.count("implemented on the `torch` backend") == 1

    def test_the_qwen_example_declares_enabled_false(self):
        """The example matches what ships: declared checkpoints stay disabled."""
        written = yaml.safe_load(qwen_models_example())["models"]

        assert written
        for model in written.values():
            assert model.get("enabled") is False

    @pytest.mark.parametrize(
        "heading",
        ["Adding a new model", "Disabling a model", "Adding or renaming voices"],
    )
    def test_the_task_subsection_is_gone(self, heading):
        """The table and the two paragraphs now carry what these subsections said."""
        assert f"#### {heading}" not in README.read_text()


class TestSileroDocumentation:
    def test_the_readme_says_how_a_silero_model_info_maps_to_its_registry_entry(self):
        """The operator is told which registry is read and where the file is stored."""
        readme = README.read_text()
        flattened = " ".join(readme.split())

        assert "#### Silero" in readme
        assert "`<models_dir>/silero/<section>/<upstream id>.pt`" in flattened
        assert "looks its model up in the Silero `models.yml` registry" in flattened

    def test_the_upstream_id_field_row_points_at_the_model_id_default(self):
        """The table states the fallback without repeating either engine's storage."""
        row = next(
            line for line in README.read_text().splitlines() if line.startswith("| `upstream_id`")
        )

        assert "the model's id" in row
        assert "Silero" not in row
        assert "Qwen3" not in row


class TestShippedQwenExample:
    def test_the_shipped_example_declares_both_checkpoint_families(self):
        """The same two families ship in config.yml, not only in the README."""
        config = shipped_models()
        storage = storage_for_models(
            {
                model_id: {**data, "enabled": True}
                for model_id, data in config.items()
                if model_id.startswith("qwen3_")
            }
        )

        assert_qwen_families(storage)

    def test_the_shipped_example_is_declared_but_disabled(self):
        """Declaring a checkpoint must not download it on a fresh boot.

        A Model Info is served only when it is enabled, so an example left with
        `enabled: false` costs nothing until an operator opts in.
        """
        config = shipped_models()
        storage = shipped_storage()

        assert set(declared_model_ids()) >= {
            QWEN_BASE_MODEL,
            QWEN_CUSTOM_VOICE_MODEL,
        }
        assert config[QWEN_BASE_MODEL]["enabled"] is False
        assert config[QWEN_CUSTOM_VOICE_MODEL]["enabled"] is False
        served = {model_info.id for model_info in storage.get_model_infos()}
        assert served
        assert QWEN_BASE_MODEL not in served
        assert QWEN_CUSTOM_VOICE_MODEL not in served


def shipped_voice(voice_id: str) -> Voice:
    """A Voice the shipped config declares, read the way the server reads it."""
    voice = storage_for_models(
        {model_id: {**data, "enabled": True} for model_id, data in shipped_models().items()}
    ).get_voice(voice_id)

    assert voice is not None, f"{voice_id} is not declared by the shipped config"
    return voice


class TestShippedReferenceAudio:
    """The shipped cloning Voice's Reference Audio has to be a file that is there."""

    def test_the_shipped_reference_audio_is_a_file_at_the_path_its_voice_names(self):
        """A path naming nothing builds no Voice Prompt, only a failure at warm-up."""
        voice = shipped_voice(f"{QWEN_BASE_MODEL}-{QWEN_BASE_VOICE}")

        assert voice.ref_audio, "the cloning Voice names no Reference Audio"
        assert (
            REPO_ROOT / voice.ref_audio
        ).is_file(), f"{voice.ref_audio} is named by the shipped Voice but is not a file"

    def test_the_shipped_reference_audio_lives_under_the_voice_profiles_directory(self):
        """Reference Audio has one home, and the directory it moved from is gone."""
        voice = shipped_voice(f"{QWEN_BASE_MODEL}-{QWEN_BASE_VOICE}")

        assert Path(voice.ref_audio).parent == VOICE_PROFILES_DIR
        assert not (REPO_ROOT / "data" / "reference").exists()

    def test_the_readme_cloning_example_names_the_shipped_reference_audio(self):
        """The path and extension a reader replaces are the ones that ship."""
        voice = shipped_voice(f"{QWEN_BASE_MODEL}-{QWEN_BASE_VOICE}")
        readme = README.read_text()
        example = yaml.safe_load(qwen_models_example())
        readme_ref_audio = example["models"][QWEN_BASE_MODEL]["voices"][0]["ref_audio"]
        qwen_section = readme.split("#### Qwen3-TTS", 1)[1].split("\n####", 1)[0]

        assert readme_ref_audio == voice.ref_audio
        assert voice.ref_audio in readme
        assert "data/reference/" not in qwen_section


class TestShippedWarmup:
    def test_only_silero_ru_is_declared_warm_in_the_shipped_config(self):
        """A fresh boot warms the one model the shipped config flags for it."""
        config = shipped_models()
        storage = shipped_storage()

        warmed = [model_info.id for model_info in storage.get_model_infos() if model_info.warmup]

        assert warmed == [SILERO_RU_MODEL]
        assert config[SILERO_RU_MODEL]["warmup"] is True
        assert "warmup" not in config[SILERO_EN_MODEL]
        assert config[QWEN_BASE_MODEL]["enabled"] is False


def voice_warmup_paragraph() -> str:
    """The paragraph introducing a Voice's `warmup` flag."""
    paragraphs = README.read_text().split("\n\n")
    return next(p for p in paragraphs if "A Voice's `warmup: true`" in p)


def flattened(text: str) -> str:
    """A document as one line, so a sample taken across wrapped lines is found."""
    return " ".join(re.sub("#", " ", text).split())


class TestWarmupVoiceDocumentation:
    """The README and config.yml tell the operator how Voice warm-up is selected."""

    def test_the_readme_documents_the_voice_warmup_flag_and_cache_cap(self):
        """Both the flag and the cap that bounds it are written down."""
        readme = " ".join(README.read_text().split())

        assert "`warmup`" in readme
        assert "`max_voice_prompts`" in readme

    def test_the_readme_states_the_defaults(self):
        """The defaults a reader is told are the defaults the server ships."""
        default_max_voice_prompts = Settings.model_fields["max_voice_prompts"].default
        readme = " ".join(README.read_text().split())

        assert f"`max_voice_prompts` (default {default_max_voice_prompts})" in readme
        assert "the default is `false`" not in readme
        warmup_rows = [
            line for line in README.read_text().splitlines() if line.startswith("| `warmup`")
        ]
        assert warmup_rows
        for row in warmup_rows:
            assert "`false`" in row

    def test_the_readme_says_which_voice_has_a_prompt_to_warm(self):
        """A warm-up flag on a Voice means a Voice Prompt, not a Speaker."""
        paragraph = " ".join(voice_warmup_paragraph().split())

        assert "Reference Audio" in paragraph
        assert "Silero" in paragraph

    def test_the_readme_documents_the_cap_behaviour(self):
        """The per-model cache cap is stated with the evictee, the excess and failed builds."""
        readme = " ".join(README.read_text().split())

        assert "maximum number of Voice Prompts to cache in memory per loaded model" in readme
        assert "not one global cache" in readme
        assert "The least recently used Voice Prompt is evicted when limit reached" in readme
        assert "no more flagged Voices are warmed than the cache can keep" in readme
        assert "a prompt build that fails is skipped" in readme

    def test_the_documented_model_and_voice_flags_are_the_ones_the_config_parses(self):
        """A flag written as documented takes effect when the config is read."""
        config = yaml.safe_load(CONFIG_YML.read_text())
        assert "enabled" in config["models"][QWEN_BASE_MODEL]
        assert "warmup" not in config["models"][SILERO_EN_MODEL]

        storage = storage_for_models(config["models"])
        assert storage.get_model_info(SILERO_RU_MODEL).warmup is True
        assert storage.get_model_info(SILERO_EN_MODEL).warmup is False

    def test_the_config_yml_comments_match_the_readme_language(self):
        """A phrase the config.yml comments make must say what the README says."""
        readme = flattened(README.read_text())
        config = flattened(CONFIG_YML.read_text())

        shared_phrases = [
            "Voice Prompts to cache in memory per loaded model",
            "The least recently used Voice Prompt is evicted when limit reached",
        ]

        for phrase in shared_phrases:
            assert phrase in readme
            assert phrase in config

    def test_the_glossary_records_the_voice_prompt_warmup_term(self):
        """The settled term is there for future sessions, with what it avoids."""
        glossary = GLOSSARY.read_text()
        entry = flat_glossary_entry("Voice Prompt Warm-up")

        assert "**Voice Prompt warm-up**" not in glossary
        assert "_Avoid_:" in entry
        assert "Reference Audio" in entry
        assert "`max_voice_prompts`" not in entry


class TestDocumentedTypesExist:
    def test_no_type_is_documented_that_the_code_has_no_such_type_for(self):
        """A normalization type the enum does not have falls back silently to simple."""
        documented = set(re.findall(r"`(simple|llm|openai)`", README.read_text()))

        assert documented, "the readme documents no normalization type, so nothing is checked"
        assert documented <= {member.value for member in NormalizationType}, (
            f"documented but not a type the code has: "
            f"{sorted(documented - {m.value for m in NormalizationType})}"
        )

    def test_every_type_value_written_in_an_example_is_a_type_the_code_has(self):
        """The same, for the values inside the yaml examples rather than the tables."""
        values = {
            declared["type"]
            for example in yaml_examples(README.read_text())
            for model in yaml.safe_load(example).get("models", {}).values()
            for voice in model.get("voices", [])
            for formats in [voice.get("normalization", {})]
            for by_format in formats.values()
            for declared in by_format.values()
            if declared.get("type") is not None
        }

        assert values, "no example writes a normalization type, so nothing is checked"
        assert values <= {
            member.value for member in NormalizationType
        }, f"an example writes a type the code does not have: {sorted(values)}"


class TestDocumentedTablesMatchTheShapes:
    def test_the_models_table_documents_fields_a_model_info_has(self):
        """A documented key the shape has no field for is a key nothing reads."""
        documented = documented_fields("Models")
        known = set(ModelInfo.__dataclass_fields__) | {"voices", "enabled"}

        assert documented, "no model fields are documented, so nothing is checked"
        assert (
            documented <= known
        ), f"documented but not a Model Info field: {sorted(documented - known)}"

    def test_the_voices_table_documents_fields_a_voice_has(self):
        """The table is the field reference, so it must cover every config key a Voice reads."""
        documented = documented_fields("Voices")
        known = set(VoiceConfig.model_fields)

        assert documented, "no voice fields are documented, so nothing is checked"
        assert documented == known, (
            f"documented but not a Voice field: {sorted(documented - known)}; "
            f"Voice fields not documented: {sorted(known - documented)}"
        )

    def test_every_documented_normalization_field_names_a_text_format(self):
        """An override is read per Language and Text Format; a key naming neither is dropped.

        A shape without a Text Format level parses into nothing at all, so the key is
        written down and silently ignored.
        """
        documented = documented_fields("Voice normalization")
        text_formats = [member.value for member in TextFormat]

        assert documented, "no normalization fields are documented, so nothing is checked"
        for field in documented:
            assert any(
                text_format in field for text_format in text_formats
            ), f"{field} names no Text Format, so nothing would read it"


class TestDocumentedLayoutMatchesTheServer:
    """The Docker run command the README documents, against how the server lays out."""

    def test_the_image_declares_no_volume_of_its_own(self):
        """A cached model survives a restart only through a mount the run command makes.

        The image bakes nothing: the directory the TTS Engine caches models into is
        created at runtime, so a run command that does not mount it loses them.
        """
        assert "VOLUME" not in DOCKERFILE.read_text()

    def test_the_documented_run_command_mounts_the_models_directory(self):
        """The mount covers the directory the server defaults to, on both sides.

        `./models` is what the server resolves relative to its working directory, and
        `/app` is that working directory in the image — so this is the one pair of
        paths that puts the host's cached models where the server looks.
        """
        assert f"WORKDIR {IMAGE_WORKDIR}" in DOCKERFILE.read_text()
        assert f"./{MODELS_DIR}:{IMAGE_WORKDIR}/{MODELS_DIR}" in README.read_text()

    def test_the_models_directory_is_the_default(self):
        """The mounted directory is the one the server uses when nothing says otherwise."""
        from src.config import Settings

        assert Settings.model_fields["models_dir"].default == MODELS_DIR


class TestDocumentedNameIsTheInstalledOne:
    """The name a reader clones and types is the name the distribution installs."""

    def test_the_documented_command_is_the_installed_command(self):
        assert COMMAND in README.read_text()

    def test_the_documented_clone_url_names_the_project_not_an_engine(self):
        """Cloning must land on the project, whatever engines it aggregates."""
        assert f"{PROJECT_URL}.git" in README.read_text()
        assert "silero-server" not in README.read_text()

    def test_the_documented_image_tag_names_the_project(self):
        assert f"{IMAGE_TAG}:latest" in README.read_text()


def quick_start_section() -> str:
    """The Quick Start material, up to the first top-level section."""
    return README.read_text().split("## Quick Start", 1)[1].split("\n## ", 1)[0]


def configuration_section() -> str:
    """The Configuration section, up to the next top-level section."""
    return README.read_text().split("## Configuration", 1)[1].split("\n## ", 1)[0]


def audio_output_section() -> str:
    """The Audio Output subsection, up to the next top-level section."""
    return README.read_text().split("### Audio Output", 1)[1].split("\n## ", 1)[0]


def ci_section() -> str:
    """The CI/CD section, up to the next top-level section."""
    return README.read_text().split("## CI/CD", 1)[1].split("\n## ", 1)[0]


def docker_run_command() -> str:
    """The Docker `Run the container` command, as a single line."""
    section = README.read_text().split("### Docker", 1)[1].split("\n### ", 1)[0]
    command = next(
        block
        for block in re.findall(r"```bash\n(.*?)```", section, re.DOTALL)
        if "docker run" in block
    )

    return " ".join(command.split())


class TestDocumentedConfigurationLocation:
    def test_the_config_flag_moves_only_the_yaml_file(self):
        """Relative paths stay anchored to where the command is run."""
        section = " ".join(quick_start_section().split())

        assert "`--config` moves only the YAML file" in section
        assert "`models/`" in section
        assert (
            "relative Reference Audio paths still resolve against the working directory" in section
        )


class TestDocumentedConfigurationPriority:
    def test_the_priority_list_names_every_source_in_order(self):
        """The source chain matches the order Settings actually resolves sources in."""
        section = configuration_section()
        items = [line for line in section.splitlines() if re.match(r"^\d+\. ", line)]

        assert len(items) == 5
        assert "CLI arguments" in items[0]
        assert "OS environment" in items[1]
        assert "`.env`" in items[2]
        assert "config.yml" in items[3]
        assert "Defaults" in items[4]
        assert "TTS_CONFIG_PATH" in section

    def test_no_section_claims_a_value_is_settable_only_in_config_yml(self):
        """Structured blocks have no CLI flag, but they are still settings sources."""
        readme = " ".join(README.read_text().split())

        assert "has no environment setting" not in readme
        assert "config.yml-only" not in readme
        assert "no CLI flag — set it in `config.yml`" in readme


class TestDocumentedDockerRun:
    def test_the_run_command_binds_the_uri_for_the_published_port(self):
        """Publishing the port is not enough when the server listens on loopback."""
        command = docker_run_command()

        assert "-p 10200:10200" in command
        assert "-e TTS_URI=tcp://0.0.0.0:10200" in command


class TestDocumentedEnvType:
    def test_the_error_behaviour_is_stated_without_setup_advice(self):
        """The shipped configuration is production, so no setup advice is pinned."""
        section = " ".join(quick_start_section().split())

        assert "`env_type` is `development`" in section
        assert "`production`" in section
        assert "Internal Server Error" in section
        assert "Run in development" not in section
        assert "setting things up" not in section


class TestDocumentedAudioOutput:
    @staticmethod
    def section() -> str:
        return " ".join(audio_output_section().split())

    def test_the_output_is_raw_pcm_without_a_container_or_header(self):
        section = self.section()

        assert "Format: raw PCM" in section
        assert "no WAV container or header" in section

    def test_the_silero_rate_rule_matches_the_engine(self):
        section = self.section()

        assert "the highest supported rate at or below" in section
        assert "clamped to the model's minimum and maximum" in section

    def test_qwen3_reports_the_checkpoint_rate_and_output_is_16_bit_mono(self):
        section = self.section()

        assert "Qwen3-TTS uses the checkpoint's own sample rate" in section
        assert "16-bit signed integer" in section
        assert "mono (1 channel)" in section


class TestDocumentedCI:
    def test_the_workflows_run_on_pushes_and_pull_requests(self):
        """The documented triggers are the on: keys the workflow actually declares."""
        section = " ".join(ci_section().split())
        workflow = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text()

        assert "pushes and pull requests" in section
        assert "On every push:" not in section
        assert "push:" in workflow
        assert "pull_request:" in workflow


class TestDocumentedConfigComments:
    def test_the_structured_blocks_say_they_are_set_in_yaml_with_no_cli_flags(self):
        config = CONFIG_YML.read_text()
        blocks = [
            config.split("# Settings for Silero models.", 1)[1].split("\nsilero:", 1)[0],
            config.split("# Text normalization settings.", 1)[1].split("\nnormalization:", 1)[0],
        ]

        for block in blocks:
            assert "Env only (not available via CLI)" not in block
            assert "set in YAML and generate no CLI flags" in block


OPENAI_HD_MODEL = "openai_tts_hd"
OPENAI_API_BASE_URL = "https://api.openai.com/v1"
PROXY_KEY_VARIABLE = "OPENAI_TTS_HUB_API_KEY"
PROXY_GUIDE_URL = "https://platform.openai.com/docs/guides/text-to-speech"


def proxy_section() -> str:
    """The Proxy subsection of the README, up to the next subsection heading."""
    return README.read_text().split("#### Proxy", 1)[1].split("\n####", 1)[0]


def proxy_example() -> str:
    """The YAML sample a reader can copy from the Proxy subsection."""
    return next(e for e in yaml_examples(proxy_section()) if "engine_type: proxy" in e)


class TestProxyDocumentation:
    """The README describes the family/backend split and the explicit key policy."""

    def test_the_models_table_documents_the_proxy_config_field(self):
        """A reader can find the block a Proxy Model Info needs."""
        assert "proxy_config" in documented_fields("Models")

    def test_the_example_declares_the_disabled_provider_model_and_voices(self):
        """The sample says what to write, including its staged, disabled state."""
        written = yaml.safe_load(proxy_example())["models"][OPENAI_HD_MODEL]

        assert written["engine_type"] == "proxy"
        assert written["backend_type"] == "openai"
        assert written["enabled"] is False
        assert written["ssml_supported"] is False
        assert written["upstream_id"] == "tts-1-hd"
        assert written["proxy_config"] == {
            "base_url": OPENAI_API_BASE_URL,
            "api_key_env": PROXY_KEY_VARIABLE,
        }
        assert [voice["speaker"] for voice in written["voices"]] == ["alloy", "nova"]

    def test_the_example_is_read_as_the_server_writes_it(self, monkeypatch, tmp_path):
        """Copying the sample produces a Model Info and Voices mapped to the provider."""
        storage = load_example(monkeypatch, tmp_path, proxy_example(), 0, enable_models=True)

        model_info = storage.get_model_info(OPENAI_HD_MODEL)
        assert model_info is not None
        assert model_info.engine_type is EngineType.PROXY
        assert model_info.backend_type is BackendType.OPENAI
        assert model_info.upstream_id == "tts-1-hd"
        assert (model_info.proxy_config.base_url, model_info.proxy_config.api_key_env) == (
            OPENAI_API_BASE_URL,
            PROXY_KEY_VARIABLE,
        )
        assert storage.get_voice(f"{OPENAI_HD_MODEL}-alloy").speaker == "alloy"
        assert storage.get_voice(f"{OPENAI_HD_MODEL}-nova").speaker == "nova"

    def test_the_section_states_the_process_environment_only_key_policy(self):
        """The named variable is the only source of the key, with no silent fallbacks."""
        section = " ".join(proxy_section().split())

        assert "process environment" in section
        assert "`.env` is not consulted" in section
        assert "no `OPENAI_API_KEY` fallback" in section
        assert "fails engine construction" in section
        assert "naming the model and the variable" in section

    def test_the_section_states_the_startup_validation_rules(self):
        """Every fault an enabled proxy entry can have is documented in one place."""
        section = " ".join(proxy_section().split())

        assert "non-blank `http(s)` `base_url`" in section
        assert "non-blank `api_key_env`" in section
        assert "`upstream_id` explicitly" in section
        assert "Every fault is reported in one error" in section
        assert "disabled entries are not checked" in section
        assert "exists only in `.env` does not satisfy" in section
        assert "SSML support" in section
        assert "family/backend" in section

    def test_the_section_attributes_proxy_voices_to_the_openai_guide(self):
        """A reader is told where the provider voice names come from."""
        section = " ".join(proxy_section().split())

        assert f"[OpenAI TTS guide]({PROXY_GUIDE_URL})" in section
        assert "voice names" in section

    def test_the_section_states_the_audio_format_and_ssml_limit(self):
        """What the client receives and what the family refuses are written down."""
        section = " ".join(proxy_section().split())

        assert "`ssml_supported: false`" in section
        assert "24,000 Hz" in section
        assert "16-bit" in section
        assert "mono" in section


class TestShippedProxyExample:
    """The shipped config carries the same staged sample the README shows."""

    def test_the_shipped_proxy_model_is_disabled_and_configured(self):
        """A fresh boot neither serves nor needs credentials for the example."""
        config = shipped_models()
        written = config[OPENAI_HD_MODEL]

        assert written["enabled"] is False
        assert written["engine_type"] == "proxy"
        assert written["backend_type"] == "openai"
        assert written["ssml_supported"] is False
        assert written["upstream_id"] == "tts-1-hd"
        assert written["proxy_config"] == {
            "base_url": OPENAI_API_BASE_URL,
            "api_key_env": PROXY_KEY_VARIABLE,
        }
        assert [voice["speaker"] for voice in written["voices"]] == ["alloy", "nova"]
        assert shipped_storage().get_model_info(OPENAI_HD_MODEL) is None


class TestProxyGlossary:
    """The domain vocabulary names the backend and the delegating family."""

    def test_the_backend_entry_defines_the_runtime_a_model_uses(self):
        entry = flat_glossary_entry("Backend")

        assert "runtime" in entry
        assert "**TTS Engine**" in entry
        assert "**Model Info**" in entry

    def test_the_proxy_entry_defines_delegation_to_a_provider(self):
        entry = flat_glossary_entry("Proxy")

        assert "delegate synthesis" in entry
        assert "provider" in entry
        assert "**Backend**" in entry

    def test_upstream_id_covers_a_provider_model_as_well_as_an_artifact(self):
        entry = flat_glossary_entry("Upstream Id")

        assert "provider model" in entry
        assert "artifact" in entry


class TestProxyAdr:
    """The decision record explains why a model owns its backend and family."""

    def test_adr_0002_records_the_per_model_backend_and_proxy_split(self):
        adr = (REPO_ROOT / "docs/adr/0002-per-model-backend.md").read_text()

        assert adr.startswith("# Per-model backend")
        assert "Proxy" in adr
        assert "`proxy`" in adr
        assert "`openai`" in adr
        assert "api_key_env" in adr
