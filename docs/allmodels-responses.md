# AllModels Responses API configuration

This example shows how to route two [AllModels](https://allmodels.io/) models
directly over the OpenAI Responses API using `codex-shim`'s native Responses
route (`wire_api: "responses"`), without translating through
`/chat/completions`.

The runnable config lives at
[`examples/allmodels-responses.models.json`](../examples/allmodels-responses.models.json):

| Local slug | Upstream model ID | Reasoning override |
| --- | --- | --- |
| `allmodels-kimi-k3-1-pro-abliterated` | `moonshotai/kimi-k3.1-pro-abliterated` | `max` |
| `allmodels-deepseek-v4-1-flash-abliterated` | `deepseek/deepseek-v4.1-flash-abliterated` | `max` |

The example keeps its existing hyphenated slugs. When migrating old threads,
set each explicit `slug` to the exact identifier stored by the previous client.
For example, `allmodels-deepseek-v4.1-flash-abliterated` retains its dot.
Generated slugs still normalize punctuation. Set `api_key_env` to the name
of your existing environment variable if it differs from the example.

The example uses a 1,048,576-token context limit for both models. It requests
8,192 output tokens by default on Kimi to avoid reserving an unnecessarily
large completion. This is a local default, not a provider limit. Check your
balance before resuming a long thread.

## Quick setup

1. Store your AllModels API key in the `ALLMODELS_API_KEY` environment variable
   (do not paste live keys into `models.json`, logs, or commits):

   ```bash
   export ALLMODELS_API_KEY="your-api-key"
   ```

   On Windows PowerShell:

   ```powershell
   [Environment]::SetEnvironmentVariable("ALLMODELS_API_KEY", "your-api-key", "User")
   ```

   Restart the shim after setting or rotating the key so the new process
   inherits it.

2. Merge the entries from `examples/allmodels-responses.models.json` into
   `~/.codex-shim/models.json`, or pass the example file directly with
   `--settings`:

   ```bash
   codex-shim --settings examples/allmodels-responses.models.json generate
   codex-shim --settings examples/allmodels-responses.models.json list
   ```

3. Start the shim and select either model slug in Codex:

   ```bash
   codex-shim --settings examples/allmodels-responses.models.json start
   ```

All outbound requests join `https://api.allmodels.io/oai` with `/responses`
once (`https://api.allmodels.io/oai/responses`). The shim uses only
`ALLMODELS_API_KEY` for these routes and never forwards ChatGPT bearer tokens,
account IDs, or session headers.

## Reasoning effort caveat

Both entries in the example set `"reasoning_effort": "max"`. Remove that field
if you want client-selected effort levels passed through unchanged.

When a response echoes `reasoning.effort: "max"`, that confirms only the API
parameter sent and reported. It cannot prove how much internal reasoning
compute the upstream model actually performed.

## Billing, privacy, and smoke tests

- **Separate billing.** AllModels calls bill your AllModels account separately
  from any ChatGPT subscription.
- **Context disclosure when switching providers.** Switching an existing thread
  from ChatGPT (or another provider) to an AllModels model can send the
  thread's history, instructions, and tool results to AllModels. Start a fresh
  thread when working with unrelated context.
- **Short smoke test vs. full agent request.** A short prompt verifies routing,
  authentication, and reported `reasoning.effort`, but it does not prove that a
  full Codex agent request (large system prompt, tool schemas, and long tool
  history) fits within available credit or upstream limits.

## Troubleshooting HTTP 402

If AllModels returns HTTP `402` (insufficient credit), `codex-shim` returns the
exact status and error body without retrying another provider or spending
another model's quota.

- Check your remaining AllModels credit balance and the total request context
  size (large agent prompts and tool outputs can hit 402 even with a small
  `max_output_tokens` cap).
- If you hit 402 during compaction, the original thread context is preserved
  and the error is surfaced with zero retries.

## Compaction and blocked threads

AllModels routes use `codex-shim`'s compaction handling documented in the
[Compaction section of `README.md`](../README.md#compaction): the example sets
`native_compaction` to false. Both explicit compaction requests and inline
`compaction_trigger` items use same-model summary compaction with tools
disabled, and `codex-shim-compaction-v1:` summaries are expanded on subsequent
turns while keeping foreign opaque compaction items out of other providers.

If an older thread is already blocked after forwarding an unsupported
`compaction_trigger`, test resuming on a copy or branch first while leaving the
original history untouched. If resuming still fails, start a fresh thread with
a short handoff summary.

## Offline verification

The test suite verifies this example without live credentials or network calls:

```bash
python -m pytest tests/test_allmodels_example.py -q
```
