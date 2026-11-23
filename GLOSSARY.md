# Wyoming TTS Hub — Domain Context

The domain of a Wyoming-protocol text-to-speech server: a **TTS Engine Hub**
aggregating **TTS Engines**, each owning **Model Infos** and the **Voices** built
on them. This context exists so one vocabulary describes configuration, the
synthesis pipeline, and the audio streamed to clients.

## Language

### Engines and models

**TTS Engine Hub**:
The top-level component that aggregates **TTS Engines** and routes each synthesis
request to the **TTS Engine** that owns the requested **Model Info**.
_Avoid_: TTS server, orchestrator

**TTS Engine**:
A backend that synthesizes speech from text for one provider family (e.g. Silero,
Qwen3-TTS, an OpenAI-compatible API), producing raw PCM audio.
_Avoid_: Speech generator, voice synthesizer

**Model Info**:
A named, language-specific model belonging to exactly one **TTS Engine**,
declaring its `engine_type`, the **Languages** it supports, whether it may be
asked to synthesize without one (`language_auto_detected`), and whether it accepts
SSML (`ssml_supported`).
_Avoid_: Neural network, PyTorch model

**Upstream Id**:
The name a **Model Info** uses to fetch its artifact from its **TTS Engine**'s
upstream source, which may differ from the Model Info's local `id`. An absent,
null, empty, or whitespace-only value means the local `id` is used. Clients,
`enabled`, `warmup`, logs, and operator-facing errors always use the local `id`.
_Avoid_: model id, remote id (when meaning the local identity)

**Enabled Model Info**:
A **Model Info** that the running instance serves, because its `enabled` flag is
true (the default). No other switch selects what is served.
_Avoid_: Active Model Info, loaded model, warmed-up model

### Voices

**Speaker**:
The engine-level voice profile within a **Model Info** that the owning **TTS
Engine** selects during synthesis (e.g. a Silero speaker like `aidar`, or an
OpenAI voice name like `alloy`). Speakers are model-specific — the same speaker
name may refer to different profiles across different models.
_Avoid_: Voice (when meaning a speaker profile)

**Voice**:
A named, user-facing preset that references exactly one **Model Info** and the
engine-specific parameters for speaking in it — a **Speaker** within that **Model
Info**, or **Reference Audio** and the text spoken in it for cloning-style engines.
Multiple **Voices** can map to the same **Speaker** within a **Model Info**.
_Avoid_: Speaker (when meaning a named voice)

**Reference Audio**:
The audio a **Voice** carries as the source of its timbre for a cloning **TTS
Engine**, kept under `data/voice_profiles/`. It is input to a **Voice Prompt**,
not audio that is played back.
_Avoid_: voice sample, reference clip, sample

**Voice Prompt**:
The model-side conditioning built from a **Voice**'s **Reference Audio** that
stands in for that **Voice** during cloning synthesis. It is not an LLM **Prompt**
and carries no instruction text.
_Avoid_: Prompt, clone prompt, voice embedding

**Voice Prompt warm-up**:
The pre-building of a **Voice**'s **Voice Prompt** at engine warm-up, before any
request needs it, selected by the **Voice**'s `warmup` flag. Only
a **Voice** with **Reference Audio** has a **Voice Prompt** to warm, the warmed
set is capped by `max_voice_prompts`, and a prompt build that fails is skipped
without stopping warm-up.
_Avoid_: voice preloading, prompt warmup

**VoiceNormalization**:
A per-**Voice**, per-**Text Format**, per-**Language** override of normalization
settings, linking a **Voice** to a normalization type and optionally to a reusable
**Prompt**.
_Avoid_: Normalization override, voice normalisation config

**Prompt**:
A reusable LLM prompt definition declared in the `prompts` registry in `config.yml`,
keyed by id and retrieved by id when a normalization names it, specifying the
instruction text and which LLM model to use for LLM-based **Text Normalization**.
Server-wide per-Language prompts and **VoiceNormalizations** name that id — a
**Voice**'s reference taking precedence for its request — and the **Prompt** is
unrelated to a **Voice Prompt**, which conditions a cloning **TTS Engine** on
**Reference Audio**.
_Avoid_: LLM instruction, Voice Prompt

### Language and text

**Language**:
A spoken-language code (e.g. `ru`, `en`) that a **Model Info** declares it
supports. A Wyoming client may send one; `language_auto_detected` means exactly
"this **Model Info** may be asked to synthesize without a **Language**", and
nothing is detected on the server's behalf.
_Avoid_: locale, locale string

**Text Format**:
The input format a **TTS Engine** accepts for a **Model Info** during synthesis —
either `text` or `ssml`.
_Avoid_: format, text type

**Text Normalization**:
The preprocessing step applied by the **TTS Engine Hub** to text before
synthesis.
_Avoid_: Preprocessing, text cleaning, normalization (alone)

### Synthesis pipeline

**Sentence**:
A segment of text split from the input by the **TTS Engine Hub**. Multiple
Sentences are synthesized separately and streamed as a single audio response.
_Avoid_: Segment, fragment

### Audio

**Chunk**:
Raw PCM audio produced by a **TTS Engine** for streaming over the Wyoming
protocol, before Audio Post-processing.
_Avoid_: Audio packet, byte fragment, PCM segment

**Frame**:
A bounded view over one **Chunk**'s audio, in samples, produced by the final
Audio Post-processing step and sent to a Wyoming client.
_Avoid_: Packet, block, window

**Audio Post-processing**:
The middleware applied to a **Chunk** stream after a **TTS Engine** synthesizes
it, running in reverse middleware order from the terminal synthesis outwards.
Framing is its final step, splitting each **Chunk** into **Frames**; without the
framing middleware, the **TTS Engine Hub** emits raw **Chunks**.
_Avoid_: Audio pipeline, post-processing (alone)

## Relationships

- A **TTS Engine Hub** aggregates one or more **TTS Engines**, and coordinates
  warmup and shutdown across them
- A **TTS Engine** owns one or more **Model Infos**; a **Model Info** belongs to
  exactly one **TTS Engine**
- A **Model Info** supports one or more **Speakers** and one or more **Languages**
- A **Speaker** belongs to exactly one **Model Info**, and within that **Model
  Info** may be referenced by one or more **Voices**
- A **Voice** references exactly one **Model Info** and either exactly one
  **Speaker** or a **Reference Audio**; the language of its speech is derived from
  the **Model Info**
- A cloning **TTS Engine** builds a **Voice Prompt** from a **Voice**'s
  **Reference Audio**
- A **Voice** selected for **Voice Prompt warm-up** — by its `warmup` flag —
  has its **Voice Prompt** built when its engine warms; a **Voice** without
  **Reference Audio** has no Voice Prompt to warm
- A **Voice** has zero or more **VoiceNormalizations**; a **Prompt** is referenced
  by zero or more **VoiceNormalizations**. Both those references and server-wide
  per-Language prompts name a **Prompt** by the id it is declared under in the one
  `prompts` registry in `config.yml`, and it is retrieved by id when the
  normalization calls for it; a **Voice**'s reference takes precedence over a
  server-wide one
- A **Model Info**'s declared **Languages** are the source of truth advertised
  for its **Voices**
- The **TTS Engine Hub** splits text into **Sentences** so each stays within the
  configured sentence length limit, applies **Text Normalization** to each
  **Sentence**, then routes them to the **TTS Engine** that owns the requested
  **Model Info**
- A **TTS Engine** synthesizes each **Sentence** into one or more **Chunks**,
  which Audio Post-processing transforms before they are streamed over the
  Wyoming protocol
- Audio Post-processing applies middleware after synthesis, so a middleware sees
  the **Chunks** of those inside it and the **Frames** of those outside it
- A **Frame** is a view over a slice of a **Chunk**, sized by the configured frame
  duration, produced by Audio Post-processing's final framing step
- A **Model Info** is loaded on the first synthesis request for it, unless its
  `warmup` flag pre-warms it at startup; only an **Enabled Model Info** can be
  warmed
- Only the **Voices** of **Enabled Model Infos** are advertised over the Wyoming
  protocol, plus their per-**Model Info** **Languages**
- A **Text Format** is chosen per request rather than advertised: the Wyoming
  protocol announces a **Voice**, its **Languages** and its speakers, and says
  nothing about **Text Formats**
- A **Model Info** that does not declare SSML support (`ssml_supported`) refuses
  an SSML request; plain text is always accepted
- A **Language** sent by a client is validated against the selected **Model
  Info**'s declared **Languages**, and the request is refused on a mismatch
- An omitted **Language** is filled in from the **Model Info**'s sole declared
  **Language**, but only when that **Model Info** declares exactly one and does
  not auto-detect
- A **Model Info** declaring several **Languages** and no
  `language_auto_detected` has neither a **Language** to fill in nor one to
  invent, so a request reaching it without one is refused with an error naming
  the **Model Info** and every declared **Language**
- A **VoiceNormalization** overrides the server-wide normalization default for
  its **Voice**, **Text Format** and **Language** combination