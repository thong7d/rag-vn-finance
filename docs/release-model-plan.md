# Immutable release model plans

Status: provider-plan construction and shared generation/decomposition execution are implemented.
FastAPI admission, persistence and startup are not yet wired to this plan. D4 remains open.

`ReleaseModelPlan.from_manifest` captures the selected manifest and all declared model
credentials once. Each provider uses a code-owned endpoint and the manifest's name, model,
key environment identifier and SDK timeout. A missing declared credential refuses construction
instead of silently changing the fallback sequence. The same credential identifier must resolve
consistently for generation and decomposition. Secret values are absent from plan reprs and
are masked by Pydantic JSON serialization. Plans are process resources, never release artifacts.

Construction compares actual shared prompt fingerprints with the manifest. Runtime images must
retain the source needed for fingerprinting and keep deployed code immutable. This is not a
mechanism for hot-swapping prompt Python modules inside a running process.

Explicit plans passed to `stream_answer` and `decompose_query` select all model decisions
without reading global settings. Generation retains attempt IDs, source-first delivery,
fallback resets, propagated cancellation and client/stream ownership. It bounds the combined
system/user prompt bytes and sends the selected output-token limit and temperature.
Decomposition bounds the question and complete prompt before opening a provider, bounds raw
output size to 64 KiB, and returns at most the selected subquery count with each string at most
1,000 characters. Invalid output/provider errors degrade to the original query.
The configured SDK timeout bounds transport waits, not total streaming duration; the outer
60-second request deadline remains required.

The conservative reservation is:

`provider_count * (max_input_bytes + 1024 + generation_max_output_tokens)`

When decomposition is requested, add:

`decomposition_max_input_bytes + 1024 + decomposition_max_output_tokens`

Every failed or partial generation attempt is included. Input bytes pessimistically stand in
for text tokens, with a fixed protocol allowance. This is admission accounting, not measured
provider token usage or cost. Actual usage/cost instrumentation remains O3 work.

The existing API still calls the same engines through temporary legacy-plan adapters. Those
adapters capture current settings once, retain the old provider choices and preserve the
existing API during the staged migration. In particular, legacy Mistral 2506 remains there;
the verified release configuration selects dated model 2603. Remove both legacy adapters when
the verified runtime is selected before request persistence. Do not claim this intermediate
state makes production serving release-bound.

Offline verification against actual unpromoted release
94375d81a4d10721cd92285367c3530b9a118c7a62865bd59c8b5ce75e175779
confirmed five captured providers, matching prompt fingerprints, a 130,240-unit generation
reservation and a 156,288-unit reservation including decomposition. Three real artifact passages
fit the prompt envelopes and the generator emitted sources before any provider call.
That check made zero model-provider calls; it does not prove credential authorization,
model availability during inference, answer quality, latency or ASGI snapshot behavior.

Sources:

- [Google OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai): Google endpoint
  and compatible chat-completion requests.
- [Mistral chat completion](https://docs.mistral.ai/api/endpoint/chat): model selection,
  message format and output-token limits.
- Local frozen runtime uses openai 3.49.0, httpx 0.28.1 and Pydantic 2.14.3. Existing SDK
  construction/ownership patterns are retained and provider-boundary tests exercise requests.
