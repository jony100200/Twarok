# Connect AI agents

Twarok serves compatible GGUF models through a local OpenAI-compatible API. The client remains responsible for deciding when to call tools, validating arguments and executing authorized actions.

## Connect a client

1. Start a compatible local model using the [quickstart](GETTING_STARTED.md).
2. Configure your client with base URL `http://127.0.0.1:8098/v1` and the model ID reported by `/v1/models`.
3. Run `twarok connect --help` to see the supported configuration helpers. Inspect a generated configuration before applying it.
4. Test ordinary chat and tool calls on the actual model; tool-call quality depends on the model and backend.

## Reduce repeated work

Keep stable system instructions and tool definitions before task-specific content so compatible backends can reuse the prompt prefix. Measure total prefill and decode tokens, time to first token and complete task time instead of counting only generated tokens.

Optional native decision scoring requires a compatible backend. Automatic tool-family planning is an experimental development feature, not a qualified capability of the first downloadable CPU package. Twarok does not execute tools, grant permissions or schedule other model services.

[Command reference](REFERENCE.md) · [Performance evidence](PERFORMANCE.md)
