# Choose the execution backend per Model Info, not per server

Backend selection lives on each **Model Info**, not on the server. A Model
Info's **TTS Engine** family says whether the Hub runs the model's weights or
delegates synthesis over the network, while its backend names the driver that
executes it. Per-model selection is required because one deployment must serve
local and delegated models side by side, and because a delegated family may gain
further provider drivers without becoming a new family; a server-wide
`backend_type` could serve only one backend, and deriving the backend from the
family would freeze that pairing. `openai` is therefore a backend, not a family:
the delegated family is `proxy`, and the OpenAI speech protocol is one way to
execute it.

**Considered options**: a server-wide backend (rejected: mixed deployments
impossible) and deriving the backend from the family (rejected: prevents a
family from using a new driver and hides the driver from configuration).

**Consequences**: `backend_type` moves from the top-level settings to each
`models` entry, defaulting to `torch`; `--backend_type` and `TTS_BACKEND_TYPE`
disappear. `EngineType.OPENAI` is removed; `EngineType.PROXY` with
`BackendType.OPENAI` replaces it. A `proxy` model on a backend with no
registered builder is rejected when its engine is built, not by startup
validation.