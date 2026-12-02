# Connect AI agents

Twarok serves compatible GGUF models through a local OpenAI-compatible API. The client remains responsible for deciding when to call tools, validating arguments and executing authorized actions.

## Connect a client

1. Start a compatible local model using the [quickstart](GETTING_STARTED.md).
2. Configure your client with base URL `http://127.0.0.1:8098/v1` and the model ID reported by `/v1/models`.
3. Run `twarok connect --help` to see the supported configuration helpers. Inspect a generated configuration before applying it.
4. Test ordinary chat and tool calls on the actual model; tool-call quality depends on the model and backend.

## Reduce repeated work

Keep stable system instructions and tool definitions before task-specific content so compatible backends can reuse the prompt prefix. Measure total prefill and decode tokens, time to first token and complete task time instead of counting only generated tokens.

## Experimental tool-family planning

`POST /twarok/v1/tool-plan` is an explicit planning call, separate from chat. It uses the configured native decision backend and existing gateway admission, model-grant and timeout checks. The route is covered by model-free tests; real decision-model quality and end-to-end token savings are not yet qualified. Use a compatible decision model with decision sequences enabled.

Example request (replace the model ID with the served decision model):

```json
{
  "model": "decision-model",
  "task": "Inspect the source file",
  "allowed_tools": ["read_file", "render_image"],
  "required_tools": [],
  "tools": [
    {"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}},
    {"type":"function","function":{"name":"render_image","parameters":{"type":"object"}}}
  ],
  "families": [
    {"description":"Read source files","tools":["read_file"]},
    {"description":"Render visual assets","tools":["render_image"]}
  ]
}
```

Export the current permitted tool definitions and capability families from the client's existing registry. Twarok submits one bounded boolean decision per family, not the full tool schemas, to the decision model. A probability of at least 0.8 selects a family; at most 0.2 excludes it. Any ambiguity, missing answer or absence of a positive family returns every allowed tool, explicitly marked as a fallback. Required tools are retained. Every allowed tool must belong to a family or be required. Limits: 128 tools, 16 families, 8 KiB task, 512 bytes per family description, 1 MiB request body.

Use the returned `tools` in a separate chat request to your chosen main model. The caller remains responsible for authorization, selecting additional capabilities on demand and validating/executing calls; a client-supplied allowlist is not a server-side authorization grant. This route never executes tools. Decision probabilities are not guarantees of relevance. No new capability registry or model scheduler is introduced.

The response reports serialized schema byte counts and native decision usage if returned, not estimated model tokens or latency. To measure a real gain, compare full-tool chat against decision + selected-tool chat on the same tasks, count all prefill and decode tokens (including decision input), measure total latency and verify task completion. The model-free fixture can be reproduced with `cargo test --locked hundred_tool_catalogue_schema_bytes -- --nocapture`; it is not a real-model benchmark.

[Command reference](REFERENCE.md) | [Performance evidence](PERFORMANCE.md)
