---
title: E5 Embedding Api
emoji: 🚀
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 6.30.0
python_version: '3.12'
app_file: app.py
pinned: false
license: mit
---

Pinned multilingual E5 inference. The existing `/encode` endpoint keeps its list output,
prefix handling, empty-input behavior and unnormalized vectors. Model/tokenizer weights
are now loaded from the full commit
`3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3`.

`/metadata` does not allocate a GPU. `/encode_pinned(text, kind)` accepts `query` or
`passage`, applies that kind's prefix to the exact original text, refuses overlength
inputs instead of truncating them and returns normalized FP32 vectors with contract and
input hashes. Both inference endpoints share a serial GPU queue.

The dependency file is exported from this directory's separate uv.lock. The Space SDK and
ZeroGPU platform may add dependencies; a requirements hash does not attest the complete
host image. Record actual runtime versions and compare real passage canaries before accepting
a deployment. Metadata is an operational check, not cryptographic remote attestation.

See https://huggingface.co/docs/hub/spaces-zerogpu and
https://huggingface.co/intfloat/multilingual-e5-large for the implementation patterns.
