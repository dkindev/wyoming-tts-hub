# Wyoming TTS Hub

A [Wyoming protocol](https://github.com/OHF-Voice/wyoming) TTS server built around
a **TTS Engine Hub**: it aggregates **TTS Engines** behind one endpoint and routes
each synthesis request to the TTS Engine that owns the requested **Model Info**.
It integrates with Home Assistant, streams synthesis, and supports optional
per-Voice LLM **Text Normalization**.

## Models

**Model Infos** and **Voices** are declared together in the top-level `models:`
block of `config.yml` (this block has no CLI flag). Three TTS Engine families are
available:

| TTS Engine family | `engine_type` | Backend (`backend_type`) | Example Model Infos in `config.yml` (Upstream Id) | Shipped state |
|-------------------|---------------|--------------------------|---------------------------------------------------|---------------|
| Silero | `silero` | `torch` | `silero_ru` (`v5_6_ru`), `silero_en` (`v3_en`) | Enabled |
| Qwen3-TTS | `qwen3` | `torch` | `qwen3_base` (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`), `qwen3_custom_voice` (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`) | Disabled (`enabled: false`) |
| Proxy (OpenAI-compatible API) | `proxy` | `openai` | `openai_tts_hd` (`tts-1-hd`) | Disabled (`enabled: false`) |

Silero entries omit `enabled`, so the default `true` applies and they are served
out of the box. The Qwen3-TTS and Proxy examples ship disabled (`enabled: false`),
so no checkpoint is downloaded and no provider API is called until you opt in.
See [Model Infos](docs/CONFIGURATION.md#model-infos) and
[TTS Engine Families](docs/CONFIGURATION.md#tts-engine-families) in
[`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) for every field, engine-specific
option, and validation rule.

## Why this project

- **One Wyoming endpoint for multiple TTS Engines** — Model Infos from Silero,
  Qwen3-TTS, and Proxy are served from a single Wyoming server.
- **Per-Model-Info local or OpenAI-compatible Backend** — each Model Info declares
  a `backend_type`: `torch` runs Silero or Qwen3-TTS locally, while `openai`
  delegates a Proxy to an OpenAI-compatible audio API.
- **Streaming synthesis** — input is split into **Sentences** and audio streams
  to the client as each Sentence is synthesized.
- **Home Assistant and zeroconf discovery** — works with Home Assistant's
  Wyoming integration and advertises itself over zeroconf.

Supporting features:

- **Per-Voice, per-Language LLM Text Normalization** — a **VoiceNormalization**
  overrides the server-wide settings per Voice, Language, and Text Format, using
  either the `simple` normalizer or a reusable LLM **Prompt** from the `prompts`
  registry.
- **Voice cloning and preset Speakers in one catalogue** — Qwen3-TTS Base Voices
  clone from **Reference Audio** through a cached **Voice Prompt**, while Silero,
  Qwen3-TTS CustomVoice, and Proxy Voices use preset **Speakers**.
- **Model cache with warm-up and LRU eviction** — enabled Model Infos can preload
  at startup (`warmup: true`) up to `max_models`, are evicted by decayed request
  rate, and each Enabled Model Info keeps an LRU cache of Voice Prompts
  (`max_voice_prompts`).

## Installation

### Local

```bash
git clone https://github.com/dkindev/wyoming-tts-hub.git
cd wyoming-tts-hub
uv sync --extra dev
source .venv/bin/activate
wyoming-tts-hub
```

The server listens on `tcp://127.0.0.1:10200` by default. `--config` moves only
the YAML file: the `models/` cache directory and relative Reference Audio paths
still resolve against the working directory. Run from the project root, or pass
`--config` when the YAML file lives elsewhere:

```bash
wyoming-tts-hub --config /path/to/config.yml
```

### Docker

```bash
docker build -t wyoming-tts-hub:latest .
docker run -p 10200:10200 \
  -e TTS_URI=tcp://0.0.0.0:10200 \
  -v ./data:/app/data \
  -v ./models:/app/models \
  wyoming-tts-hub:latest
```

The image exposes port `10200` for Wyoming TCP connections.

## Quick configuration

A minimal `config.yml` only needs the Model Infos and Voices you want to serve;
every other setting falls back to its default. For example:

```yaml
models:
  silero_en:
    engine_type: silero
    languages: [en]
    ssml_supported: true
    upstream_id: v3_en
    voices:
      - name: henry
        speaker: en_2
```

Configuration is resolved in this order (highest first): **CLI arguments**,
**OS environment variables** (`TTS_*`), a **`.env` file** in the working
directory, **`config.yml`** (or the path passed with `--config` /
`TTS_CONFIG_PATH`), and **code defaults**.

The shipped [`config.yml`](config.yml) comments every server-wide field, noting
its CLI flag and environment variable where available. See
[`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) for the full reference —
including [configuration precedence](docs/CONFIGURATION.md#configuration-precedence),
Model Info and Voice fields, Proxy setup, Text Normalization, and edge cases.

## Connect a client

Point any Wyoming client at the server's URI. In Home Assistant, add the
[Wyoming integration](https://www.home-assistant.io/integrations/wyoming/) and
enter the server's host and port. To try it from the command line, run a test
HTTP server in front of it:

```bash
uv run --with "wyoming[http]" python -m wyoming.http.tts_server --uri tcp://127.0.0.1:10200
```

What a client sees:

- **Voice ids** are `<Model Info id>-<voice name>`: Model Info `silero_ru`
  speaking as Voice `aidar` is offered as `silero_ru-aidar`.
- **Languages** come from the Model Info, not the Voice: every Voice of a Model
  Info is advertised with that Model Info's declared Languages.
- **Only Enabled Model Infos are advertised** — a Model Info declared with
  `enabled: false` contributes no Voices at all.
- **Discovery** uses the zeroconf name `wyoming-tts-hub`; set `zeroconf` to an
  empty string to turn it off.
- **Errors** from synthesis reach the client in full when `env_type` is
  `development`, and as a bare "Internal Server Error" when it is `production`;
  request rejections (empty text, unknown Voice or Text Format) always include
  their message.

## Audio

Requests carry text as `text` or `ssml`; an SSML request is refused when the
Model Info declares `ssml_supported: false`. Output is raw 16-bit signed mono PCM
with no WAV container or header, and the sample rate is announced per Model Info
rather than configured per client. Silero uses the highest supported rate at or
below `silero.sample_rate` (clamped to the Model Info's supported range),
Qwen3-TTS uses the checkpoint's own rate, and a Proxy uses the provider's
24,000 Hz. See [Audio](docs/CONFIGURATION.md#audio) for details.

## Development

- `pytest` — run the test suite
- `ruff check src tests` and `ruff format src tests` — lint and format
- `pre-commit install` — install the pre-commit hooks

CI runs lint and tests on GitHub Actions across Python 3.11–3.14; see
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## License

MIT — see [LICENSE](LICENSE).
