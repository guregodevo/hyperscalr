# hyperscalr

Rents GPU boxes on [vast.ai](https://vast.ai), installs [memdoorllm](https://github.com/guregodevo/memdoorllm) and [memdoor](https://github.com/guregodevo/memdoor) on them, and serves them as one OpenAI-compatible endpoint. One Go binary, standard library only. Formerly boostr.

| | |
|---|---|
| One command for N boxes | `up --count N` rents the N cheapest offers that match the filters and waits until each has memdoorllm, the model and memdoor installed |
| One command to start, one to end | `pool up --count N --model M` rents the boxes, serves the pool and adds them; `pool down` destroys them |
| One endpoint | `pool serve` takes `/v1/chat/completions` and forwards each request to a box's memdoorllm, streaming |
| A run stays on one box | the run (`X-Memdoor-Run`) is placed by consistent hashing with bounded load; its later requests go to the same box, where its prompt cache is |
| Freed at the end | memdoor posts `/v1/run/done` when a run ends; the run's place on its box is released |
| No build for a release | `--memdoorllm-ref latest` (the latest memdoorllm release) or `--memdoorllm-ref vX.Y.Z`, when that memdoorllm release carries `memdoorllm-linux-amd64-cuda.tar.gz`, downloads the release's CUDA build with its `install.sh` (sha256 checked) and installs neither Go nor the toolkit's build. A branch, a commit or an older release is built on the box as before. Either way memdoorllm needs a CPU with AVX2: on a Pentium Gold G5420 it stops with SIGILL as ggml loads. |
| Idempotent | `pool up` again changes nothing; `pool add` of a box in the ring whose memdoorllm answers is a no-op; `up --with` and `deploy` of the same versions change nothing |

## Getting started

```bash
go install github.com/guregodevo/hyperscalr@latest
export VAST_API_KEY=...                         # or: vastai set api-key ...
hyperscalr key add                              # your ~/.ssh public key, once per account
```

1. Rent the boxes and serve them. The command returns when the boxes that are ready are in the pool, and prints the line for step 2.

   ```bash
   hyperscalr pool up --count 10 --model Inkling-2-Mini-4bit --slots 2 \
     --gpu "A40,RTX 6000Ada" --min-gpu-ram 45 --max-price 1.2
   ```

2. Point memdoor at the pool as a company AI gateway, then run as usual.

   ```bash
   export AI_GATEWAY_BASE_URL=http://127.0.0.1:18900/v1 AI_GATEWAY_API=chat AI_GATEWAY_TOKEN=unused MEMDOOR_MODEL=Inkling-2-Mini-4bit
   memdoor gateway &
   memdoor workflow run <workflow>                # one run: one box
   ```

3. Destroy the boxes and stop the pool.

   ```bash
   hyperscalr pool down
   ```

| `pool up` | |
|---|---|
| Rents | `--count` boxes, the cheapest on-demand offers that match the filters; each starts memdoorllm with `--slots` requests decoded together |
| Serves | starts `pool serve` on `--addr` in a process of its own (output in `pool.log`), unless a pool answers there |
| Adds | each box whose setup is done, through an ssh tunnel to its memdoorllm |
| Again | changes nothing when `--count` boxes serve; rents the difference when fewer do; waits on a box still installing |
| A box whose setup fails | is named with the end of its log, stays rented until `pool down` or `hyperscalr rm ID`, and the others serve |
| Another model, slot count or address | refused while the pool has boxes: `pool down` first |
| State | `pool.json` in `hyperscalr/` under the user's config folder: the pool's address and pid, the model, the ids of the boxes it rented. Written at each rental, before the wait |

`pool down` destroys the boxes in that file that still exist and stops the pool `pool up` started. Boxes added with `pool add` are not its own and are left.

### Step by step

`pool up` is these commands:

1. Rent the boxes. The command returns when every box is ready and prints their ids.

   ```bash
   hyperscalr up --count 10 --gpu "A40,RTX 6000Ada" --min-gpu-ram 45 --max-price 1.2 \
     --with memdoorllm,memdoor --model Inkling-2-Mini-4bit --slots 2
   ```

2. With `--slots` each box has started memdoorllm itself, and step 2 is done. Without it, start memdoorllm on each box.

   ```bash
   for id in ID1 ID2 ...; do
     hyperscalr ssh $id 'MEMDOORLLM_PARALLEL=2 MEMDOORLLM_GGML_DEVICE=gpu setsid -f memdoorllm serve --host 127.0.0.1 --port 8093 --model Inkling-2-Mini-4bit >> /root/memdoorllm.log 2>&1'
   done
   ```

3. Serve the pool and add the boxes. `pool add` opens an ssh tunnel to each box's memdoorllm and checks `/health`.

   ```bash
   hyperscalr pool serve &                       # http://127.0.0.1:18900
   hyperscalr pool add ID1 ID2 ...
   hyperscalr pool ls
   ```

4. Point memdoor at the pool as a company AI gateway, then run as usual.

   ```bash
   export AI_GATEWAY_BASE_URL=http://127.0.0.1:18900/v1 AI_GATEWAY_API=chat AI_GATEWAY_TOKEN=unused
   export MEMDOOR_MODEL=Inkling-2-Mini-4bit
   memdoor gateway &
   memdoor workflow run <workflow>                # one run: one box
   ```

5. Destroy the boxes.

   ```bash
   hyperscalr stop ID                            # destroys the instance and its disk
   ```

## Speed before renting

`hyperscalr speed MODEL` estimates a model's decode speed and $ a million tokens on each offer, from the model's exact bytes and the card's measured bandwidth, memory and FLOPS. Nothing is rented. The model's `config.json` and safetensors headers are read by byte range and cached by commit (`~/Library/Caches/hyperscalr/models`, `~/.cache/hyperscalr/models`).

```bash
hyperscalr speed Inkling-2-Mini-4bit --openrouter thinkingmachines/inkling-2-mini --context 16384 --gpu "RTX 5090,RTX A6000"
```

| Term | Formula |
|---|---|
| bytes a step, B streams | Σ layers · passes · (dense + experts · u(B)) + output head + B · cache read |
| u(B), share of a layer's E experts touched | 1 − (1 − k/E)^B: uniform routing, the most bytes any routing reads |
| cache read a stream | full attention: 2 · kv heads · head dim · 2 B · context; sliding: capped at the window; linear: the state, read and written |
| step time | max(bytes / bandwidth, B · FLOPs a token / FLOPS) |
| tok/s | 1/step a stream, B/step the box; B is the most streams that fit in memory, or the most that keep `--speed` |
| $/M | $/h ÷ (3,600 · box tok/s) · 10⁶; input: prefill at the card's FLOPS |

The figures are ceilings. Checked against memdoorllm, one stream (Inkling 2 Mini, 2026-11-28):

| Card | Context | Ceiling | memdoorllm | Share |
|---|---|---|---|---|
| RTX A6000 | ~7k | 184 tok/s | 45.7 | 25% |
| RTX 5090 | ~1.9k | 431.5 tok/s | 82.2 | 19% |

Many streams on one RTX 5090, ~1,400-token prompts, 1,024 out (2026-11-29, #12, #16):

| Model | Streams | Ceiling | memdoorllm | Share | $/M out | Cheapest OpenRouter host |
|---|---|---|---|---|---|---|
| Qwen3.8-27B 4-bit | 12 | ~870 tok/s | 312.8 | 36% | 0.435 at $0.49/h | StreamLake, $1.05 |
| Inkling 2 Mini 4-bit | 40 | 1,539 tok/s | 462.5 | 30% | 0.378 at $0.63/h | Darkbloom, $0.105 |

The 27B on a box costs less than the API from 4 streams. With ~16k-token prompts it does not: 2 streams fit ($2.58/M), 4 with memdoorllm's `MEMDOORLLM_KV=q8_0` ($2.16/M). Inkling cannot reach Darkbloom on one 5090: $0.105/M needs 1,667 tok/s at $0.63/h, above the ceiling. The memdoorllm settings and the full sweeps are in memdoorllm's `docs/performance.md`.

vast.ai's FLOPS figure is FP32 without tensor cores, so a card marked `compute` may still be memory bound.

## The pool

| | |
|---|---|
| Key | `X-Memdoor-Run`: memdoor's workflow run for every step of it, else the turn's run, else the conversation (memdoor #414) |
| Placement | SHA-256 ring, 150 virtual nodes a box; a new run goes to the first box clockwise from its key under the bound, ceil(1.25 × (runs + 1) / boxes) |
| Sticky | a placed run keeps its box while the box is in the ring, drained or not |
| Release | `POST /v1/run/done?run=<key>`; memdoor sends it at the end of a workflow run or a turn |
| Members | `POST /add`, `/drain`, `/remove`; `GET /ring`. `pool add` and `pool ls` use them |
| State | in memory: a restarted pool starts empty. With `pool serve --state` the boxes, the runs and their boxes are written to `ring.json` (beside `pool.json`) at each change and read back at start: a run in flight keeps its box. A box that is a vast.ai instance and no longer exists is dropped and its runs are placed again; when vast.ai does not answer, every box is kept. `pool down` removes the file |
| Packed (`pool serve --pack`) | a new run goes to the live box with a free slot that holds the most runs; a box's slots are what `pool add --slots S` gave it (1 without). With every box full, the box the least past its slots takes the run. The pool sends a box S calls at a time and holds the others until one ends |

The scale loop runs every `--every` (30 s). Each of these is off unless given.

| Flag | Does |
|---|---|
| `pool serve --act --idle D --min N` | a box with no run for D is drained, forgotten and destroyed on vast.ai, while more than N boxes are live. Without `--act` the loop logs what it would do. The loop does not rent: `pool up` does |
| `pool serve --max-spend X` | the pool's boxes may cost X dollars in all: for each box in the ring or rented by `pool up`, vast.ai's $/h times the hours since it started, plus the last figure of each box destroyed since. At X the pool closes: a new run gets 429, a run placed before keeps its box, and each box is destroyed when its runs have ended, with or without `--act` |
| `pool up --idle D` / `--max-spend X` / `--pack` | start the pool with `--act --min 0 --idle D`, `--max-spend X`, `--pack`. They are read when `pool up` starts the pool, not when one is serving already. At the ceiling `pool up` rents nothing |

A box the loop could not destroy stays in the ring, drained, and is tried again at the next tick. The figures are kept in `spend.json` beside `pool.json`, so a restarted pool does not count from $0; `pool down` removes it.

### One run, 2026-11-28

| | |
|---|---|
| Work | 64 LiveCodeBench problems, single-call workflow, Inkling 2 Mini 4-bit on memdoorllm v0.1.24 |
| Boxes | 10, A40 / RTX 6000 Ada / A100, $0.56-0.94/h, `MEMDOORLLM_PARALLEL=2` |
| Concurrency | 10 runs at a time from one memdoor gateway |
| Wall clock | 84 min; median problem 587 s |
| Cost | $21.54 for the 10 boxes (vast.ai charges), about 2 h 10 min each from rental to destroy, setup included |

Without run done the pool counted finished runs, put three live runs on a 2-slot box, and three replies stalled. With run done, reruns sat one a box and the ring was back to 0 runs at the end.

### The grant

A redirected call carries a grant: two base64url parts (no padding) joined by a dot, the JSON below and its Ed25519 signature by the endpoint. The signature is over the first part as sent.

| Field | Is |
|---|---|
| `kid` | the API key's id, never the key |
| `model` | the model the request body names |
| `run` | the client's run (`X-Memdoor-Run`) |
| `host` | the box it is for: the instance id |
| `exp` | Unix seconds; the call must start before |
| `max_tokens` | cap on output tokens; absent for none |

A box refuses a grant that is not signed by the endpoint, has expired, names another host or names a model it does not serve (package `grant`, `Verify`). The client's API key is not in the redirect, and Go, curl, the OpenAI SDKs and memdoor do not send `Authorization` on to another host. Go does send it to a subdomain of the first host: a box must not be named under the endpoint's own name.

With `--redirect` the pool does not see a call end: `--key-concurrent` and `--pack`'s hold on calls past a box's slots do not apply to redirected calls.

## Commands

| Command | Does |
|---|---|
| `hyperscalr offers [filters]` | the cheapest matching offers; needs no key |
| `hyperscalr up --image IMG --disk GB [filters]` | rents the cheapest match, waits until it runs, prints the ssh command |
| `hyperscalr up … --replace-after 15m` | destroys an instance not running after that long, or running with an ssh that has not answered for that long, and rents the next cheapest match on another host, up to 3 times; without it `up` waits on the first |
| `hyperscalr up … --count N` | rents the N cheapest matching offers in one command, one instance each, and waits for each |
| `hyperscalr up … --with memdoorllm,memdoor` | also installs them, and returns when they are ready (below) |
| `hyperscalr up … --with memdoorllm --slots S` | the box also starts memdoorllm with S requests decoded together, on port 8093, and is ready only once memdoorllm answers `/health` on the GPU; without `--slots` memdoorllm is installed and not started |
| `hyperscalr up … --onstart SCRIPT --ready` | runs your own script at start and waits until it writes `/root/hyperscalr-ready`; a script that writes `/root/hyperscalr-failed` ends the wait with the end of `/root/hyperscalr-setup.log` |
| `hyperscalr up … --slots S --guard 30m` | a box that starts memdoorllm destroys itself after that long with no model call (the GPU under 5% in every 5 s sample), whatever the pool and your host do; 30m unless given, `--guard 0` turns it off. `pool up` takes it too. The log is `/root/hyperscalr-guard.log` |
| `hyperscalr deploy ID --with memdoorllm,memdoor` | installs them on a running instance, or upgrades what has another version |
| `hyperscalr recipe memdoorllm,memdoor` | prints the setup script `--with` runs |
| `hyperscalr wait ID [--timeout 1h]` | the same wait for an instance already rented or started again |
| `hyperscalr ls` | your instances: state, $/h, uptime, ssh address |
| `hyperscalr ssh ID [command]` | ssh into one |
| `hyperscalr logs ID [--tail N]` | its container log |
| `hyperscalr stop ID` | destroy it and its disk: a stopped box bills its disk, and its host may rent the GPU out before it starts again |
| `hyperscalr stop ID --keep` / `hyperscalr start ID` | stop it and keep its disk (billed), or start a kept one again; when the host's GPUs are rented out, vast.ai queues the start, hyperscalr says so, and `hyperscalr stop --keep ID` cancels it |
| `hyperscalr rm ID` | destroy it and its disk |
| `hyperscalr credit` | the account's balance |
| `hyperscalr pool up --count N --model M [--slots S] [filters]` | rents the boxes missing from N, starts the pool, adds the boxes, prints memdoor's variables; `--memdoorllm-ref`, `--model-rev`, `--replace-after`, `--ready-timeout`, `--addr` as for `up` and `pool serve` |
| `hyperscalr pool up --public [--usage-url URL] …` | the boxes face the internet. Each is rented with memdoorllm's port mapped, the endpoint's grant key, its own name (the instance's label) and, with `--usage-url`, its own usage key: its memdoorllm listens on every address and answers a model call only to a grant this endpoint signed for it. The pool is started with `--auth --redirect`; the ring is changed on `--admin` (127.0.0.1:18901). A client needs an API key (`hyperscalr apikey add NAME`) and gets its reply from the box, not through the pool. Plain HTTP to the box until each box has a name and a certificate. Needs a memdoorllm with grants (`--memdoorllm-ref main` until a release has them) |
| `hyperscalr pool down` | destroys every box `pool up` rented and stops the pool |
| `hyperscalr pool serve [--addr 127.0.0.1:18900]` | the ring memdoor sends its requests to (`AI_GATEWAY_BASE_URL=http://127.0.0.1:18900/v1`, `AI_GATEWAY_API=chat`); each run (`X-Memdoor-Run`) stays on one box, placed by consistent hashing |
| `hyperscalr pool add ID...` | opens an ssh tunnel to each box's memdoorllm (`--port 8093`), checks `/health`, adds it to the ring; a box already in the ring whose memdoorllm answers is left as it is |
| `hyperscalr pool serve --act --idle 15m` / `--max-spend X` | destroys a box with no run for that long; closes the pool at X dollars (The pool, above) |
| `hyperscalr pool serve --pack` | fills a box to its slots before using the next (above); off unless given |
| `hyperscalr pool add ID... --slots S` | the box's memdoorllm decodes S requests together (`MEMDOORLLM_PARALLEL`, `up --slots`); read by `--pack` |
| `hyperscalr pool serve --auth [--admin 127.0.0.1:18901]` | `/v1/chat/completions` and `/v1/run/done` need `Authorization: Bearer KEY`; another request gets 401 before a box is chosen. The routes that change the ring (`/add`, `/drain`, `/remove`, `/ring`) leave `--addr` and are served on `--admin`: `pool add --pool http://127.0.0.1:18901 ID`. A box never sees the client's key. A run belongs to its key: two keys naming the same run do not share its place. Off unless given |
| `hyperscalr pool serve --auth --key-rate N --key-concurrent M` | each key may make N chat calls a minute (it may burst to N at once) and have M in flight; a call past either gets 429 with `Retry-After` before a box is chosen. `/v1/run/done` is never limited. 0: no limit |
| `hyperscalr pool serve --auth --tls-cert FILE --tls-key FILE` | `--addr` serves HTTPS only (TLS 1.2 or later); plain HTTP gets 400. The files are read again when the certificate file changes, so a renewal (certbot, acme.sh) needs no restart. `--admin` stays plain HTTP on localhost. hyperscalr does not get the certificate itself |
| `hyperscalr pool serve --auth --redirect` | a chat call placed on a box that has a public address (`pool add --public https://host:port ID`) is answered with `307` to `<public>/v1/chat/completions?grant=…`: the client sends the same request to the box and the reply does not pass through the pool. A box with no public address is forwarded to as before. `--grant-ttl 1m` is how long a grant is good to start a call, `--grant-max-tokens N` its cap on output tokens. Off unless given |
| `hyperscalr grant pubkey` / `verify GRANT HOST MODEL` | the public half of the key grants are signed with (`grant.key` beside `pool.json`, 0600, made at first use), for the box's memdoorllm; and a check of one grant |
| `hyperscalr usage` | calls, prompt tokens, output tokens and seconds per API key, as the boxes reported them. With `--redirect` the pool serves `POST /v1/usage`: a box's memdoorllm posts one report a redirected call, signed with its usage key; a report is written to `usage.jsonl` (beside `pool.json`) and counted once, however often it is posted. A report not signed by the host it names gets 401 |
| `hyperscalr usage key HOST` | the key box HOST signs its reports with (`MEMDOORLLM_USAGE_KEY` on the box), derived from `usage.key` (0600, made at first use): a box holds its own key only |
| `hyperscalr apikey add NAME` / `ls` / `revoke ID` | the keys `--auth` accepts, in `apikeys.json` beside `pool.json` (mode 0600). `add` prints the key once; the file keeps its SHA-256. A served pool reads a new or revoked key at its next request |
| `hyperscalr pool ls` | the ring's boxes, their endpoints, runs and slots |

## Filters

| Flag | Default | Why |
|---|---|---|
| `--gpu "H100 SXM,H100 PCIE"` | any | names as vast.ai writes them |
| `--gpus N` | 1 | GPUs per machine |
| `--min-gpu-ram GB` | none | memory per GPU |
| `--max-price $/h` | none | the whole machine's rate |
| `--min-disk GB` | 60, or `--disk` | too small and the container dies mid-download |
| `--min-down Mb/s` | 500 | a slow link is paid for while it downloads |
| `--min-cuda V` | 12.8 | an older driver fails the image at start (CUDA error 804) |
| `--exclude-geo CN,HK` | CN,HK | `""` for none |
| `--unverified` | off | unverified hosts are cheaper and likelier to vanish |
| `--bid` | off | the interruptible tier, at the offer's minimum bid unless `--bid-price` |

An image must be pinned to a tag or a digest. `:latest` is refused: a moving tag cannot be reproduced.

## A deployment: memdoorllm and memdoor

```bash
hyperscalr up --gpu "RTX 5090" --with memdoorllm,memdoor    # returns when both are installed
hyperscalr ssh ID 'memdoorllm serve --port 8093 --model Qwen3.8-27B-4bit'
hyperscalr up --gpu "RTX 5090" --with memdoorllm --slots 4   # or: the box starts memdoorllm itself, 4 slots, port 8093
hyperscalr deploy ID --with memdoorllm,memdoor              # later: upgrade what has a newer version
hyperscalr stop ID                                     # done: destroyed
hyperscalr stop ID --keep                              # or kept: hyperscalr start ID && hyperscalr wait ID
```

A deployment is repeatable and idempotent:

| | |
|---|---|
| Repeatable | `up` and `deploy` resolve each moving name to an exact version before the box sees it: `--memdoorllm-ref` (default `main`) to a commit, the model's `--model-rev` (default `main`) to a revision, `--memdoor` (default `latest`) to a release tag. They print the versions and the flags that ask for the same ones again. Go is pinned (1.25.0), memdoor's release is checked against its SHA256SUMS. |
| Idempotent | the box keeps what is at its asked version and upgrades, or rolls back, what is not: memdoorllm is rebuilt only for another commit, a model file is fetched only when missing or short, memdoor reinstalled only for another release. A deploy of the same versions changes nothing. |
| Restart | a box kept with `hyperscalr stop --keep` and started again is ready in seconds. `deploy` saves its script as `/root/hyperscalr-setup.sh`, and a box started again runs that one: the last versions deployed, never the ones it was rented with. |

`--with` writes the script from the recipes in [`recipes/`](recipes); `hyperscalr recipe memdoorllm,memdoor` prints it. The image defaults to `nvidia/cuda:12.9.1-devel-ubuntu22.04` and the disk to 60 GB. The box writes `/root/hyperscalr-manifest` (what is installed), `/root/hyperscalr-ready` when done, `/root/hyperscalr-failed` and `/root/hyperscalr-setup.log` on an error; `up` and `deploy` print the manifest, or the end of the log.

## memdoorllm on an H100

[`examples/memdoorllm-h100.sh`](examples/memdoorllm-h100.sh) builds [memdoorllm](https://github.com/guregodevo/memdoorllm) with CUDA and pulls `Qwen3.8-27B-4bit`.

```bash
hyperscalr offers --gpu "H100 SXM" --limit 5
hyperscalr up --gpu "H100 SXM" --image nvidia/cuda:12.9.1-devel-ubuntu22.04 --disk 150 \
  --onstart examples/memdoorllm-h100.sh --label memdoorllm-h100
hyperscalr ssh ID 'tail -f /root/memdoorllm-setup.log'     # /root/memdoorllm-ready when done
hyperscalr stop ID --keep                              # between runs
```

## Origin

The client is a port of memdoor's `pkg/provision` (removed 2026-09-18). It keeps the rules that came from failed rentals: the default filters above, a deleted instance reported as gone rather than as an outage, and an instance found by its label when vast.ai's create reply does not name it. The model fitting, vLLM recipe and billing of the old broker are not part of it.
