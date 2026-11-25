# Per-model backend and the proxy/openai split

## Context

The server once chose one execution backend for every model. That made a model
that delegates synthesis to a provider impossible to serve alongside local
Silero and Qwen3 models: the choice belonged to the server rather than to the
model being synthesized. The vocabulary also conflated a TTS Engine family with
the runtime that executes it.

## Decision

Each Model Info declares its own `backend_type`; an absent value means `torch`.
The Engine Factory selects an engine from the family (`engine_type`) and the
backend together, so a pair with no registered engine is refused with both names.
Torch is still configured at startup for the local engines, but no server-wide
backend remains.

Families name *what builds* a model, backends name *where it runs*: `silero` and
`qwen3` run on `torch`, while the `proxy` family runs on the `openai` backend.
A Proxy Model Info sends its `upstream_id` as the provider's logical model, its
Voice's speaker as the provider voice, and returns the provider's 24 kHz,
16-bit, mono PCM. Its `proxy_config` carries the service `base_url` and a
mandatory `api_key_env`: the key is read from that process environment variable
only, with no dotenv lookup and no `OPENAI_API_KEY` fallback, and a missing key
fails engine construction naming the model and the variable.

The shipped `openai_tts_hd` example is disabled and declares
`ssml_supported: false`, so a fresh boot needs no provider credentials.

## Consequences

A provider-backed model can be staged and enabled independently of the local
models, and adding a backend does not change the local engines. Operators must
name a key variable explicitly and export it themselves; nothing guesses a
credential on their behalf. Validation of an enabled Proxy Model Info's
configuration is a separate concern from this engine-selection decision.
