# R4 research Agent

The installed `rsi-agent-run --factory MODULE:FACTORY --workspace PUBLIC --state PRIVATE`
advances one native model turn or polls the current trial. The trusted factory supplies
the trajectory-bound LabClient and provider. Invoke the same command after restart.
The private state directory contains provider turn receipts (native session ID, usage,
decision and compaction), frozen requests and public parent snapshots. Mount only the
editable public tree, the per-session provider home and the scoped relay in the guest.
A failed technical trial waits for repair under its existing run ID. A lost Lab
acknowledgement replays that frozen request. A model call of uncertain outcome requires
its native response to be reconciled before a further model call. The trusted gateway owns request-level billing. Native provider usage
and compaction are recorded in each completed turn, including resumed turns.

Supply Claude, Codex or DSH with workspace_transport and the site's scoped model socket.
DSH uses its native SDK's start_session/resume_session. Claude can use built-in workspace
tools or an explicit trusted MCP configuration. For Codex supply the site's Responses
provider and model catalog. Each provider requests high effort and leaves the output limit
to the native client. Configure Claude's ANTHROPIC_BASE_URL or Codex's Responses base
URL to the sandbox loopback relay. Mount the scoped SDK/binary in /opt and keep the
session home across process restarts. Only the host controller calls trial and final.

For Codex 0.172.0, give session_home a node-local filesystem that
supports its SQLite database. On the original shared filesystem the initial
turn returned normally but resume failed with "list_turns is not supported yet".
Keep controller state and frozen requests in persistent storage. To move the
native home, wait for the CLI and its writers to exit, archive the complete
private home including hidden files, then restore it to a local directory
before resuming the original thread. Each turn receipt preserves the raw native
usage. Codex reports session totals on resume; turn_usage records the difference
between adjacent receipts. Missing or decreasing counters cannot certify a charge.

The CPU fixture under tests/fixtures/r4_agent installs a trusted example factory; its
recorded responses let operators rehearse with the framework's real TrustedLab without
a model account. Its replay.py takes ENV HEALTHY_LINEAR_FIT_REQUEST FRESH_OUTPUT.
For production replace the fixture factory with the site's public LabClient binding
and isolated native provider.

## Archived v1 launcher

The module preserves the native Claude Code runner, persistent session, phase launch intents,
MCP tools, provider streaming validation and API accounting from CodeRL Agent commit
`e1a8542ff613ec659f7cbfa37a59f5f7cc47603d`. It no longer imports the Lab implementation or
reads its private configuration, trial or state files. All research operations use
`robust_rsi.contracts.client.Client`.

## Initialize and run

The trusted maintainer supplies a research endpoint implementing `contracts.client`.
Create a Harness specification with `robust_rsi.agent.legacy_controller.initialize(root, endpoint, agent, launch=...)`.
The `agent` dictionary supplies `model`, `endpoint`, optional `thinking_tokens`,
`research_prompt` and `system_prompt`. The private launch dictionary additionally supplies
`installation`, `credential_path`, `budget_root`, `budget_limits` and optional `pricing`.
The installation has `node/bin/node`, `claude-js/cli.js` and optionally `bin/bwrap`.
Credentials are JSON with an `api_key`; they are never mounted into the native namespace.
The maintainer enables actual provider calls with `allow_paid_calls=True` only for an
explicit real run. Engineering examples use `engine='recorded'` and do not enable calls.

Start `python -m robust_rsi.agent.legacy_controller start --spec /absolute/agent/SPEC.json` and
query the same command with `status`. The research endpoint must already be serving.
Its trusted execution service owns job admission and GPU state.
`test` pauses the native stage, feedback resumes the same session, and durable `submit`
ends research permanently even while final training or result collection is in progress.
Unknown stage/API outcomes retain their original intent and require reconciliation;
they are never replayed as new calls.

## Budget gateway

The native API gateway uses `robust_rsi.core.budgets.Ledger`. Pricing declares
provider, currency, version and `rates_per_token` keyed by provider usage fields. A strict
currency cap requires explicit `input_tokens`, `output_tokens`, `cache_read_input_tokens`
and `cache_creation_input_tokens` rates; zero requires the provider's billing contract.
Finite token limits use those exact resource names with unit `tokens`; currency uses
`api_currency` with the declared currency as its unit. Unsupported dimensions fail
before a provider request. A strict
input or currency cap also requires `pricing.input_bound_entrypoint`, a trusted
maintainer-supplied `module:function` that computes a valid upper bound for that provider's
complete request. The bound function is not research code. Without such a bound the
configuration cannot claim a strict input/currency cap; output token caps can still use
the native `max_tokens` value only if the provider guarantees it. Providers with
compatibility overrides must supply `pricing.output_bound_entrypoint`, a trusted
`module:function` returning the complete output billing bound. See
`docs/DEEPSEEK_BUDGET.md` for the text-only Flash profile. Partial usage remains
unknown and retains reservations. An unresolved API reservation blocks another
API identity sharing the ledger; engineering and pilot cannot reset that fence.
No price, cache discount or missing token value is inferred as zero.

