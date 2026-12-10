# Chutes: publish each served model's facts in its /v1/models listing

- Upstream surface: Chutes starter guide https://chutes.ai/docs/guides/starter-guide
  (OpenAI-compatible API at llm.chutes.ai/v1; public discovery at
  `GET /v1/models` with context/prices/modalities).
- Deliverables: `client/check.ts` (reference client, bun/node) and `server/`
  (a listing item whose `describedby` carries a model-layer facts document in
  the published shape, contract H4; fixture follows the starter guide's
  DeepSeek-V4-Flash TEE example and its 1M-token context).
- Integration point (host side): the `/v1/models` response builder — one
  descriptor per item from the route's own facts (H1-H5), so clients learn
  the window the serving chute actually offers; client precedence is C4.
- Verification: `bun client/check.ts server/listing.json deepseek-ai/DeepSeek-V4-Flash-0731-TEE`
  prints `{"model":"deepseek-ai/DeepSeek-V4-Flash-0731-TEE","layer":"model","context":1000000,"output":8192}`
  with digest and size verified.
