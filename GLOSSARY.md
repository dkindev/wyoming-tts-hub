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
A component that synthesizes speech from text for one provider family (e.g.
Silero, Qwen3-TTS or Proxy), producing raw PCM audio by local inference or by
delegating to a provider service.
_Avoid_: Speech generator, voice synthesizer

**Backend**:
The runtime that executes a **TTS Engine** for one **Model Info**, declared per
Model Info rather than chosen once for the whole server: local models run on
torch, while a **Proxy** delegates through the OpenAI backend.
_Avoid_: server backend, global backend

**Proxy**:
A **TTS Engine** family whose Model Infos delegate synthesis to a provider
service over the network instead of loading local weights. It carries the
provider model to ask for and the connection details for reaching that service,
and relies on the **Backend** its Model Info declares to carry the request.
_Avoid_: remote model, cloud model

**Model Info**:
A named, language-specific model belonging to exactly one **TTS Engine**,
declaring the **Languages** it supports, whether it may be asked to synthesize
without one, and whether it accepts SSML.
_Avoid_: Neural network, PyTorch model

**Upstream Id**:
A **Model Info** always carries a concrete Upstream Id; the name it uses outside
this server when it differs from its local id (fetched artifact or provider
model a **Proxy** delegates to). An omitted or blank `upstream_id` in
configuration means the local id is used; clients address the **Model Info** by
its local id.
_Avoid_: model id, remote id (when meaning the local identity)

**Enabled Model Info**:
A **Model Info** that the running instance serves.
_Avoid_: Active Model Info, loaded model, warmed-up model

**Predefined Data**:
The immutable, startup-validated catalogue of **Model Infos**, **Voices**,
**VoiceNormalizations** and **Prompts** an instance serves, assembled from
configuration and infrastructure. It is not the configuration itself and not the
storage that indexes it.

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
Engine**. It is input to a **Voice Prompt**, not audio that is played back.
_Avoid_: voice sample, reference clip, sample

**Voice Prompt**:
The model-side conditioning built from a **Voice**'s **Reference Audio** that
stands in for that **Voice** during cloning synthesis. It is not an LLM **Prompt**
and carries no instruction text.
_Avoid_: Prompt, clone prompt, voice embedding

**Voice Prompt Warm-up**:
The pre-building of a **Voice**'s **Voice Prompt** at engine warm-up, before
synthesis begins. Only a **Voice** with **Reference Audio** has a **Voice Prompt**
to warm, the warmed set is capped, and a build that fails is skipped without
stopping warm-up.
_Avoid_: voice preloading, prompt warmup

**VoiceNormalization**:
A per-**Voice**, per-**Text Format**, per-**Language** override of normalization
settings, linking a **Voice** to a normalization type and optionally to a reusable
**Prompt**.
_Avoid_: Normalization override, voice normalisation config

**Prompt**:
A reusable instruction for LLM-based **Text Normalization**, referenced by id by a
**VoiceNormalization** or a server-wide per-**Language** default. It is unrelated
to a **Voice Prompt**, which conditions a cloning **TTS Engine** on **Reference
Audio**.
_Avoid_: LLM instruction, Voice Prompt

### Language and text

**Language**:
A spoken-language code (e.g. `ru`, `en`) that a **Model Info** declares it
supports. A Wyoming client may send one, and nothing is detected on the server's
behalf.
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
Audio produced by a **TTS Engine** for streaming over the Wyoming protocol, before
Audio Post-processing.
_Avoid_: Audio packet, byte fragment, PCM segment

**Frame**:
A bounded view over one **Chunk**'s audio, in samples, produced by the final
Audio Post-processing step and sent to a Wyoming client.
_Avoid_: Packet, block, window

**Audio Post-processing**:
The processing applied to a **Chunk** stream after a **TTS Engine** synthesizes
it, before the audio reaches a client. Framing is its final step, splitting each
**Chunk** into **Frames**; without framing, the **TTS Engine Hub** sends the
**Chunks** as they are.
_Avoid_: Audio pipeline, post-processing (alone)

## Relationships

- A **TTS Engine Hub** aggregates one or more **TTS Engines**, and coordinates
  warm-up and shutdown across them
- A **TTS Engine** owns one or more **Model Infos**
- A **Model Info** supports one or more **Speakers** and one or more **Languages**
- A **Speaker** belongs to exactly one **Model Info**, and within that **Model
  Info** may be referenced by one or more **Voices**
- The language of a **Voice**'s speech is derived from its **Model Info**
- A **Voice**'s **Voice Prompt Warm-up** requires its **Model Info** to be warmed
  at startup; otherwise the **Voice** builds its **Voice Prompt** on first use
  like any other
- A **Voice** has zero or more **VoiceNormalizations**, whose **Prompt** reference
  takes precedence over a server-wide per-**Language** default
- A **Model Info**'s declared **Languages** are the source of truth advertised
  for its **Voices**
- The **TTS Engine Hub** splits text into **Sentences** so each stays within the
  configured sentence length limit, applies **Text Normalization** to each
  **Sentence**, then routes them to the **TTS Engine** that owns the requested
  **Model Info**
- A **TTS Engine** synthesizes each **Sentence** into one or more **Chunks**,
  which Audio Post-processing transforms before they are streamed over the
  Wyoming protocol
- A **Frame**'s duration is configured, not negotiated with a client
- A **Model Info** is loaded on the first synthesis request for it, unless it is
  warmed at startup; only an **Enabled Model Info** can be warmed
- Only the **Voices** of **Enabled Model Infos** are advertised over the Wyoming
  protocol, plus their per-**Model Info** **Languages**
- A **Text Format** is chosen per request rather than advertised: the Wyoming
  protocol announces a **Voice**, its **Languages** and its speakers, and says
  nothing about **Text Formats**
- A **Model Info** that does not declare SSML support refuses an SSML request;
  plain text is always accepted
- A **Language** sent by a client is validated against the selected **Model
  Info**'s declared **Languages**, and the request is refused on a mismatch
- An omitted **Language** is filled in from the **Model Info**'s sole declared
  **Language**, but only when that **Model Info** declares exactly one and
  permits synthesis without one
- A **Model Info** declaring several **Languages** and not permitting synthesis
  without one has neither a **Language** to fill in nor one to invent, so a
  request reaching it without one is refused with an error naming the **Model
  Info** and every declared **Language**
- A **VoiceNormalization** overrides the server-wide normalization default for
  its **Voice**, **Text Format** and **Language** combination
