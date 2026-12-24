# Changelog

## 0.5.0

This release fixes security problems. Two changes can affect existing setups:

- **Breaking:** require Python 3.11 or newer. The `langsmith` and `langgraph-sdk` releases without the vulnerable `orjson` need it.
- **Breaking:** require `DASHSCOPE_API_KEY` or `api_key` for every `base_url`, not only for the default one. Without a key, the OpenAI SDK sent the user's `OPENAI_API_KEY` to the custom server.

Other changes:

- Merge streamed tool-call arguments in `ChatQwQ` once, when the call is complete. Long malformed arguments no longer block the process.
- Report tool arguments with a huge integer or very deep nesting as invalid tool calls in `ChatQwQ`, instead of ending the run.
- Remove `orjson`, which has a critical flaw and no fixed release.
- Require patched releases of `json-repair`, `urllib3`, `langsmith`, `langgraph-sdk` and `langgraph-checkpoint`.

## 0.4.0

- Require patched AnyIO for TLS hostname verification and a compatible LangGraph dependency set.
- Preserve valid streamed tool arguments and repair malformed JSON only after each complete tool call is assembled. Text and reasoning continue streaming immediately; unrepaired arguments remain inspectable.
- Keep synchronous and asynchronous invocation, streaming, and callbacks consistent, including multiple tool calls and interrupted streams.
- Respect explicit nested thinking configuration in `ChatQwen`.
- Restore Python 3.10 compatibility through the `typing-extensions` backport of `Self`.
- Update examples for supported Qwen thinking models following the retirement of DashScope's `qwq-plus` endpoint. `ChatQwQ` remains available for compatible APIs; its public default model is unchanged.
