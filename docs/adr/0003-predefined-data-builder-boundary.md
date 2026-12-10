# One startup builder owns Predefined Data validation

An instance's **Predefined Data** is built once at startup by a single builder,
`PredefinedConfigDataBuilder`, whose `build()` owns
configuration-to-environment-to-domain validation: it reads configuration,
checks what infrastructure provides (e.g. which process-environment variables
hold keys), and validates and assembles the domain catalogue — which Model
Infos are served, their Voices, VoiceNormalizations and Prompts — returning it
immutable. Every fatal check on Predefined Data lives in `build()`; every
offender across every served Model Info is reported in one aggregated error;
warnings are emitted only after every fatal check has passed. Startup builds
Predefined Data before backend setup and before the server binds; storage only
indexes what `build()` returned; no separate startup checks for Predefined Data
remain outside it.

## Unreachable or inert configuration is warned about, not refused

Configuration that is well-formed but can never affect served output is
reported as a warning rather than rejected: a server-wide Prompt keyed by a
Language no served Model Info declares; a served VoiceNormalization naming a
Language its Model Info does not declare; a disabled Model Info flagged for
warm-up. Nothing on a disabled Model Info is checked against the served
catalogue; inert configuration stages what may come later rather than blocking
what is served now.

## Disabled Model Infos stay inert

A disabled Model Info contributes no Model Info, Voice, VoiceNormalization or
Language; nothing about its Model Info, Voices or normalization overrides is
validated and no reference it makes is checked; it causes no engine
construction, checkpoint download or warm-up; and it can produce no fatal
fault. Its only trace is a warning when it is flagged for warm-up while
disabled. (Prompts are instance-level registry entries; a Prompt keyed by a
Language only a disabled Model Info would have declared is reported as
unreachable, not as faulty configuration on the disabled Model Info.)

## What deliberately remains outside the builder

- **Runtime request validation.** Whether one synthesis request can be served
  is decided per request against Predefined Data, not at startup: a request
  must name a served Voice; its text must not be blank; a Language a client
  sends must be one its Model Info declares; an omitted Language is filled in
  only when the Model Info permits it, otherwise the request is refused; an
  SSML request requires the Model Info to accept SSML; per-request Text
  Format, normalization and synthesis failures are not startup configuration
  faults.
- **Engine-construction checks.** Whether a TTS Engine can actually be built
  for a served Model Info is decided when the engine is constructed, not when
  Predefined Data is assembled: the family/backend combination must have a
  registered engine; provider credentials must be present in the process
  environment and accepted when used; checkpoints or provider models must be
  fetchable and loadable; warm-up must succeed. Engine construction can happen
  at startup warm-up or at first use, fails independently of `build()`, and
  never happens for a disabled Model Info.
  `build()` checks only what configuration and environment alone can settle;
  e.g. a Proxy Model Info's key *variable* must name a non-empty process
  environment value, but whether the key is accepted by the provider is not
  checked, and a Proxy model on a backend with no registered builder is
  rejected when its engine is built, not by startup validation. SSML support,
  `proxy_config` on other families and family/backend compatibility are left
  to the checks that already handle them later.

**Considered options**: scattered per-check validation in configuration
translation, startup, proxy checks and normalization checks (rejected: one
startup boundary, one aggregated error, warnings only after fatal checks
pass); rejecting unreachable or inert configuration (rejected); validating or
failing on disabled Model Infos (rejected); moving engine-construction checks
into `build()` (rejected); treating per-request checks as startup
configuration validation (rejected).

**Consequences**: all fatal startup checks on Predefined Data are reached
through `build()`; unreachable or inert configuration warns; disabled Model
Infos are inert; runtime request validation and engine-construction checks are
unaffected; no references to removed standalone validation entry points
remain.
