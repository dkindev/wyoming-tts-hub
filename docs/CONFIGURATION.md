# Configuration Reference

This document is the full reference for how Wyoming TTS Hub — a Wyoming-protocol
server built around a TTS Engine Hub — is configured: the Model Infos it serves,
the Voices they speak with, their VoiceNormalizations and Prompts, and the audio
it produces. Model Infos and Voices are declared in the top-level `models:`
block of `config.yml`, Prompts in the top-level `prompts` registry, and
VoiceNormalizations on each Voice. The comments in [`config.yml`](../config.yml)
list every server-wide field together with its CLI argument (where one exists)
and environment variable name.

## Configuration Precedence

Configuration is resolved with the following priority (highest first):

1. **CLI arguments** — `--uri`, `--torch_device`, `--frame_duration`, etc. The `models`,
   `silero`, `normalization` and `prompts` sections generate no CLI flags.
2. **OS environment variables** — `TTS_URI`, `TTS_TORCH__DEVICE`, `TTS_SILERO__SAMPLE_RATE`, etc.
3. **`.env` file** in the working directory — the same `TTS_` names.
4. **config.yml** — YAML file in the working directory; `TTS_CONFIG_PATH` or `--config`
   points at another.
5. **Defaults** — Default values in code.

## Model Infos

Model Infos and Voices are declared in one place: the top-level `models:` block
of `config.yml`. Like `prompts`, this block has no CLI flag — set it in
`config.yml`.

```yaml
models:
  silero_ru:
    engine_type: silero
    languages: [ru]
    ssml_supported: true
    upstream_id: v5_6_ru
    enabled: true
    warmup: true
    voices:
      - name: aidar
      - name: eugene
      - name: baya
      - name: kseniya
      - name: xenia
  silero_en:
    engine_type: silero
    languages: [en]
    ssml_supported: true
    upstream_id: v3_en
    voices:
      - name: henry
        speaker: en_2
      - name: sophia
        speaker: en_3
```

Each key under `models:` (e.g. `silero_ru`) is the Model Info's id. Supported
fields:

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `engine_type` | Yes | — | Which TTS Engine family builds it: `silero`, `qwen3`, `proxy` |
| `backend_type` | No | `torch` | Which backend executes it: `torch` or `openai`. An absent value means `torch` |
| `proxy_config` | No | — | For a Proxy Model Info, the service `base_url` and the mandatory `api_key_env` naming its key variable |
| `languages` | Yes | — | Non-empty list of Language codes it can speak, e.g. `[ru]`. A request carrying any other Language is refused |
| `enabled` | No | `true` | Whether this Model Info is served at all |
| `warmup` | No | `false` | Whether an enabled Model Info is preloaded at startup rather than on first use |
| `ssml_supported` | No | `false` | `true` when it accepts SSML. An SSML request against `false` is refused |
| `language_auto_detected` | No | `false` | `true` when it may be asked to synthesize without a Language |
| `hash_prefix` | No | — | SHA-256 prefix checked against the downloaded Silero model files |
| `revision` | No | — | Upstream commit or tag to fetch a Qwen3-TTS checkpoint at. Omit to follow upstream |
| `upstream_id` | No | the Model Info's id | Fetched artifact or provider model when it differs from the id clients use |
| `voices` | No | none | The Voices this Model Info speaks with |

### Model Info Lifecycle

A Model Info is served when its `enabled` field is true, which is the default.
Setting `enabled: false` keeps the entry in the file while contributing no engine
load and no download, so a checkpoint can be staged without being fetched on a
fresh boot. Set `enabled: true` when you want to serve it.

`warmup: true` (default `false`) preloads an enabled Model Info at startup, up to
`max_models` of them; every other served Model Info loads on the first request for it.
Only an enabled Model Info can be warmed.

An **Upstream Id** is the name a Model Info uses outside this server when it
differs from the id clients use. It is `upstream_id` when that names an artifact
or provider model, and otherwise falls back to the Model Info's local `id`; an
absent, null, empty, or whitespace-only `upstream_id` all mean the same
fallback. `upstream_id` in configuration is optional, but the resulting Model
Info always carries a concrete **Upstream Id**. The local `id` remains the
identity clients, `enabled`, `warmup`, logs, and operator-facing errors use.
For a Proxy Model Info it names the provider's logical model — `tts-1-hd`, for
example — sent as the model of each synthesis request rather than fetched.

## TTS Engine Families

`engine_type` names the TTS Engine family that builds the Model Info. `silero`
and `qwen3` are implemented on the `torch` backend:
[Silero](https://github.com/snakers4/silero-models) and
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS). The `proxy` family is
implemented on the `openai` backend: a Proxy Model Info delegates synthesis to
an OpenAI-compatible audio API rather than loading local weights. A Model Info's
own entry also names its `backend_type`, and an absent value means `torch`, so
the examples above need not declare one; a Proxy Model Info must name the
`openai` backend. Any family/backend pair with no registered engine — `proxy` on
`torch`, for example — is refused with an error naming both.

### Silero

Silero is enabled with `engine_type: silero`. The engine looks its model up in
the Silero `models.yml` registry and stores the downloaded checkpoint as
`<models_dir>/silero/<section>/<upstream id>.pt`. The Model Info `silero_en`
therefore fetches its upstream artifact `v3_en` and caches it at
`models/silero/en/v3_en.pt`, reused from there on later boots.

### Qwen3-TTS

Qwen3-TTS is enabled with `engine_type: qwen3`. The engine reads the
checkpoint's own `config.json` before loading it, so one engine serves both
supported families:

#### Base

Base checkpoints clone a Voice from its **Reference Audio**. Set `ref_audio` to
a local path or URL. Add `ref_text` with the words spoken in it; without it the
Voice is cloned from the speaker embedding alone and quality is reduced. A Base
Voice without `ref_audio` is rejected when it is first synthesized.

#### CustomVoice

CustomVoice checkpoints synthesize from a preset **Speaker**. Set `speaker` to
one of the checkpoint's speakers — `Vivian`, `Serena`, `Uncle_Fu`, `Dylan`,
`Eric`, `Ryan`, `Aiden`, `Ono_Anna` or `Sohee` — and optionally `instruct`. No
Reference Audio or Voice Prompt is involved. The 0.6B CustomVoice checkpoint
ignores instructions, so an `instruct` there is dropped with a warning.

#### Unsupported Checkpoints

VoiceDesign checkpoints are not supported: loading one fails with an error
naming the two supported families, whether at warmup or on the first request.

#### Checkpoint Storage and Revisions

Checkpoints are fetched from the Model Info's **Upstream Id** into
`<models_dir>/qwen3/<upstream id>`. The Model Info `qwen3_base` therefore
fetches its upstream artifact `Qwen/Qwen3-TTS-12Hz-1.7B-Base` and caches it at
`models/qwen3/Qwen/Qwen3-TTS-12Hz-1.7B-Base`, reused from there on later boots.
Set `revision` on the Model Info to fetch a named commit or tag instead of
following upstream. This is separate from `hash_prefix`, which applies to Silero
checkpoints and verifies the bytes of a downloaded file locally.

#### Languages and Dialect Speakers

The checkpoint maps project Language codes (`zh`, `en`, ...) onto its own
language names. On a Base checkpoint an unrecognized code falls back to
automatic detection with a warning; on a CustomVoice checkpoint it is refused.
The two dialect Speakers, `Dylan` (Beijing) and `Eric` (Sichuan), only use their
dialect when the Language is Chinese (`zh`) or the checkpoint is in
automatic-detection mode. If a client may omit the Language, declare
`language_auto_detected: true`; with any other Language those Speakers speak
that Language in their own timbre.

#### Example

This example declares one Model Info of each family; the same entries ship in
`config.yml`, with `enabled: false` on both. Replace
`data/voice_profiles/bandit.mp3` with Reference Audio for the Voice you want to
clone. Neither checkpoint is downloaded while its Model Info is disabled; set
`enabled: true` to serve one, fetched on first use, or at startup when it also
declares `warmup: true`.

```yaml
models:
  qwen3_base:
    engine_type: qwen3
    languages: [ru]
    upstream_id: Qwen/Qwen3-TTS-12Hz-1.7B-Base
    enabled: false
    # Optional: fetch this exact upstream commit instead of following upstream.
    revision: fd4b254389122332181a7c3db7f27e918eec64e3
    voices:
      - name: bandit
        ref_audio: data/voice_profiles/bandit.mp3  # replace with your own Reference Audio
        ref_text: "Привет! Я твой новый голос. Я буду жить на этой странице донатов."
  qwen3_custom_voice:
    engine_type: qwen3
    languages: [en]
    upstream_id: Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
    enabled: false
    voices:
      - name: ryan
        speaker: Ryan
        instruct: "Speak calmly and clearly."
```

### Proxy

Proxy is enabled with `engine_type: proxy` and `backend_type: openai`. It loads
no local weights: the TTS Engine sends each Sentence to an OpenAI-compatible
audio API, naming the Model Info's Upstream Id as the provider model, the
Voice's Speaker as the provider voice, and a non-empty Voice instruction as the
request's instructions. The provider voice names `alloy` and `nova` come from
the [OpenAI TTS guide](https://platform.openai.com/docs/guides/text-to-speech).

A Proxy Model Info declares `proxy_config`:

```yaml
models:
  openai_tts_hd:
    engine_type: proxy
    backend_type: openai
    languages: [en]
    ssml_supported: false
    upstream_id: tts-1-hd
    enabled: false
    proxy_config:
      base_url: https://api.openai.com/v1
      api_key_env: OPENAI_TTS_HUB_API_KEY
    voices:
      - name: alloy
        speaker: alloy
      - name: nova
        speaker: nova
```

`base_url` is the service endpoint. `api_key_env` names the process environment
variable holding the key: the named variable is read from the process
environment only, `.env` is not consulted and there is no `OPENAI_API_KEY`
fallback. An unset or empty variable fails engine construction, naming the
Model Info and the variable. Export a value for the variable you named before
enabling the Model Info; `enabled: false` keeps this example inert until then.

Every **enabled** Proxy Model Info is checked at startup. It must declare
`proxy_config` with a non-blank `http(s)` `base_url` and a non-blank
`api_key_env` naming a variable that holds a non-empty value in the process
environment, and it must declare `upstream_id` explicitly rather than inherit
the local id. Every fault is reported in one error naming the Model Info and the
field; disabled entries are not checked, and a key that exists only in `.env`
does not satisfy the check. SSML support and family/backend compatibility are
refused later by the checks that already handle them; `proxy_config` on another
family is ignored here.

Proxy declares `ssml_supported: false`, so an SSML request against it is
refused. Synthesis returns the provider's 24,000 Hz, 16-bit, mono PCM, streamed
to the client as it arrives.

## Voices

Each Voice entry has the following fields:

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `name` | Yes | — | Voice name |
| `speaker` | No | the Voice name | The preset Speaker a Silero or Qwen3-TTS CustomVoice Model Info selects |
| `ref_audio` | No | — | Reference Audio for a Qwen3-TTS Base Voice — a local path or URL. Synthesis fails without it |
| `ref_text` | No | — | The words spoken in the Reference Audio. Without it, cloning uses the speaker embedding alone and quality is reduced |
| `instruct` | No | — | Instruction for a Qwen3-TTS CustomVoice Voice. Ignored with a warning by the 0.6B CustomVoice checkpoint |
| `warmup` | No | `false` | Pre-build this Voice's Voice Prompt when its Model Info warms |
| `normalization` | No | none | Per-Language, per-Text-Format overrides of the server-wide Text Normalization settings |

### Voice Prompt Warm-up and `max_voice_prompts`

A Voice's `warmup: true` pre-builds its Voice Prompt at engine warm-up, so the
first request for that Voice skips the build: only a Voice with Reference
Audio — a Qwen3-TTS Base Voice — has a Voice Prompt, and engines that build
none, such as Silero, ignore warm-up Voices. A flagged Voice whose Model Info is
cold is built on first use like any other Voice. `max_voice_prompts` (default 8)
is the maximum number of Voice Prompts to cache in memory per enabled Model
Info, not one global cache. The least recently used Voice Prompt is evicted
when limit reached, and the same cap bounds warm-up: no more flagged Voices are
warmed than the cache can keep, the excess are skipped with a warning, and a
Voice Prompt build that fails is skipped with a warning without stopping
startup.

### VoiceNormalization

A VoiceNormalization is a per-Voice override of the server-wide Text
Normalization settings (defined in `config.yml`), keyed by Language and then by
Text Format. It can override the Text Normalization type, disable Text
Normalization entirely, or reference a custom Prompt by its id in the `prompts`
registry in `config.yml`.

```yaml
# config.yml
models:
  silero_ru:
    engine_type: silero
    languages: [ru]
    voices:
      - name: aidar
        normalization:
          ru:
            text:
              enabled: true
              type: openai
              prompt_id: ru_text
```

The `ru_text` Prompt ships in `config.yml`.

Each override is per Voice, per Text Format, per Language:

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `normalization.<language>.text.enabled` | No | `true` | Override whether Text Normalization runs for that Language and Text Format |
| `normalization.<language>.text.type` | No | `simple` | Normalizer for plain text: `simple`, `openai` |
| `normalization.<language>.text.prompt_id` | No | — | Prompt id from the `prompts` registry in `config.yml` to use for LLM-based Text Normalization |
| `normalization.<language>.ssml.enabled` | No | `true` | Override whether Text Normalization runs for that Language and Text Format |
| `normalization.<language>.ssml.type` | No | `simple` | Normalizer for SSML: `simple`, `openai` |
| `normalization.<language>.ssml.prompt_id` | No | — | Prompt id from the `prompts` registry in `config.yml` to use for LLM-based Text Normalization |

Without a `normalization` block on a Voice, the server-wide defaults from
`config.yml` apply.

A VoiceNormalization overrides the server-wide settings for its Voice, Text
Format and Language. `enabled` and `type` do not merge field by field: when an
override omits them they take the defaults in the table (`true` and `simple`),
not the server-wide values. With `type: openai`, a `prompt_id` on the Voice takes
precedence over the server-wide per-Language Prompt for that request; when the
Voice names none, the server-wide Prompt for that Language is used.

## Prompts

Prompts live in one place: the top-level `prompts` registry in `config.yml`,
keyed by id. Each entry holds the instruction text and the LLM model to send it
to; a request reaches one only by referencing its id, never by inlining text.

### Prompt Registry

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `text` | Yes | — | Instruction text for LLM-based Text Normalization |
| `model` | Yes | — | LLM model name to normalize with (e.g., `qwen3.5:4b`) |

### Prompt References

Two places reference a Prompt id from that one registry:

- **Server-wide** — `normalization.text.prompts.<language>` (and the `ssml` equivalent)
  in `config.yml` maps a Language to a Prompt id, so every request for that Language
  normalizes with it.
- **Per Voice** — `normalization.<language>.text.prompt_id` on a Voice in the
  `models` block of `config.yml` maps its override to a Prompt id. A Voice's
  reference takes precedence over the Language-level one for that request.

### Validation Failures

A reference naming an id the registry does not declare fails startup when it
sits on an Enabled Model Info — one the instance serves — with one error naming
every offender. A disabled Model Info is not validated, so a staged checkpoint
can hold a bad reference until it is enabled. A request that resolves no Prompt
is not an error: with `openai` Text Normalization that is "Text Normalization
off" for the request and the text proceeds as written; with `simple` Text
Normalization the simple normalizer still runs.

## Audio

### Supported Text Formats

- `text` — plain text
- `ssml` — Speech Synthesis Markup Language

### Audio Output

- Format: raw PCM, with no WAV container or header
- Sample rate: announced per Model Info, not configured per client. For Silero,
  the engine uses the highest supported rate at or below `silero.sample_rate`,
  clamped to the Model Info's minimum and maximum supported rates — typically
  8000, 16000, 24000 or 48000 Hz. Qwen3-TTS uses the checkpoint's own sample
  rate. Either way the client is told the rate used
- Bit depth: 16-bit signed integer
- Channels: mono (1 channel)
