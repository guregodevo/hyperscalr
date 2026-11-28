# Agent rules for hyperscalr

## Inference on any model

Before renting a card for a model, follow `.agents/skills/inference-cost.md`.

| # | Rule |
|---|---|
| 1 | Compute before renting: `hyperscalr speed MODEL --openrouter ID --context N`. It gives each card's ceiling tok/s and $/M from the model's bytes and the card's measured bandwidth, memory and FLOPS. |
| 2 | Compare with the cheapest API host for the same model and quantization. When the ceiling's $/M is above the API's on every card, do not rent to save money. |
| 3 | Measure the engine's share of the ceiling with a sweep of concurrent streams on one card, under $1, the box destroyed after. Record measured, ceiling and share. |
| 4 | Check that streams decoded together: time to first token growing by a fixed amount per request means they were queued. Never report a queued run as a batch. |
| 5 | Sample with the model's own `generation_config.json`. Another model's settings can loop a reply to its cap and bill the box for it. |
| 6 | $/M counts setup and idle time: box $/h × hours rented ÷ output tokens. |
| 7 | Rent on-demand only, never bid. Destroy a box when its run ends. |
| 8 | Numbers come from data: safetensors headers, `config.json`, the offer, the API's list. A figure without a source is flagged, not used. |
