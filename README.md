# nemo — NemoChonk-Nano-95B-A7B inference engine

Lean inference engine for `NemoChonk-Nano-95B-A7B` (Mistral 5 Nano, `nemochonk` GGUF
architecture), targeting a 16 GB CUDA GPU plus available host RAM. Routed experts that
do not fit in VRAM stay resident in locked host RAM (never streamed from disk during
inference); a small adaptive cache exchanges hot experts between host RAM and VRAM.
There is no fixed 16 GiB host-RAM cap: by default the loader budgets all available RAM
minus a 1 GiB margin (override with `--ram-gb N`).

An optional DFlash2 speculative drafter (`--draft DIR`) is supported for greedy decoding.

## Build

Requirements: CUDA toolkit with `sm_120a` support (RTX 50xx), AVX2/FMA CPU, CMake 3.24+,
Ninja (or another CMake generator).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build nemo nemo-bench
```

Basalt (`third_party/basalt`, including the Mistral 5 kernels and CPU expert pool) is a
git submodule pinned at its base commit with local kernel changes carried as
`third_party/basalt-changes.patch`; CMake applies the patch idempotently and checks its
reverse. The `ADD_CUTLASS(name)` macro in
`third_party/basalt/include/basalt/kernels/nemo_cutlass_name.hpp` appends `cutlass` to
selected kernel names; `-DNEMO_CUTLASS_KERNEL_NAMES=OFF` compiles identity names.

GGUF parsing, weight loading/permutations, state/scratch setup, routing, KV/index
caches, the host-expert cache, the DFlash2 drafter and the CLI/chat frontend are in
`src/`. `nemo-bench` runs the prompt/prefill and decode benchmark across prose, code and
structured inputs (`--ctx 4096 --pp 128 --tg 128 --spec 0|3 --draft DIR --runs 3
--warmup 3 --csv FILE --label NAME`).

## Run

Raw completion (greedy by default):

```bash
./build/nemo -m /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf \
  -p "The capital of France is" -n 64 --ctx 8192
```

Token IDs and sampling controls:

```bash
./build/nemo -m model.gguf --tokens 1,100,200 -n 32 --ctx 2048
./build/nemo -m model.gguf -p "Once upon a time" -n 128 --temp 0.7 --top-p 0.95 --top-k 40 --seed 1
```

Chat using the model's `tokenizer.chat_template` (Mistral 5 format: `[THINK]`,
`[TOOL_CALLS]NAME[ARGS]{json}`, `[TOOL_RESULTS]`):

```bash
# interactive chat is the default when no prompt/tokens/server flag is given
./build/nemo -m model.gguf --ctx 8192
./build/nemo -m model.gguf --chat -p "Explain CPU caches in two sentences." -n 128
./build/nemo -m model.gguf --chat --system "You are concise." --reasoning-effort high
```

Interactive commands: `/exit`/`/quit`, `/reset`/`/clear`, `/system TEXT`, `/help`.
Chat hides `[THINK]...[/THINK]` reasoning by default; pass `--show-thinking` to print it.
`--reasoning-effort` accepts `low`, `high` (default) or `max` (client spellings
`none`/`minimal`/`medium`/`xhigh` are mapped accordingly).

### OpenAI-compatible server and tools

```bash
./build/nemo -m model.gguf --serve --host 127.0.0.1 --port 8080 --ctx 8192 \
  --draft "/path/to/NemoChonk-Nano-95B-A7B-DFlash2" --served-model-name nemochonk
```

Endpoints: `GET /health`, `GET /v1/models`, `GET /v1/models/:id`,
`POST /v1/chat/completions` (non-streaming and SSE streaming) and
`POST /v1/completions`. Chat requests accept `messages`, OpenAI-style
`tools=[{"type":"function","function":{...}}]`, `tool_choice`
(`auto`/`none`/`required`/named function), `reasoning_effort`, `response_format`
(`text`/`json_object`/`json_schema`), `stop`, sampling controls, `max_tokens` and
`stream_options.include_usage`. Tool calls are emitted in OpenAI `tool_calls` deltas
(streaming) or in the assistant message (non-streaming), and `role: "tool"` results are
matched back to their call ids when rebuilding the prompt. Requests are serialized on
the single model instance.

### DFlash2 speculative decoding (greedy)

The TensorFold DFlash2 drafter for NemoChonk (5-layer BF16 `DFlash2DraftModel`,
`block_size=16`, 4-tap grouped dynamic convolution, `CandidateSelector` rank 256/top 32,
target block-readout taps `[0,10,19,29,39]`) can be loaded directly from its safetensors
directory:

```bash
./build/nemo -m model.gguf --draft "/path/to/NemoChonk-Nano-95B-A7B-DFlash2" \
  -p "The capital of France is" -n 256 --ctx 2048
```

Useful with `--draft-k N` (1..7 drafts verified per round; default `3`). The drafter
matrices are quantized to Q8_0 on load; the target head (`output.weight`) and token
embeddings are shared. Target verification is batched through the target's 8-row path
and uses deferred GDP replay (`gdp_commit`) for exact recurrent-state rollback after
rejected drafts, so accepted streams match non-speculative greedy decoding bit for bit
for the tested prompts. Speculative decoding is currently enabled only for greedy
decoding (`--temp 0`); with sampling (`--temp > 0`) the flag is ignored with a warning.
Verified draft tokens support both raw and chat modes.

Useful flags: `--ram-gb N`, `--vram-gb N` (caps expert VRAM budget), `--draft DIR`,
`--draft-k N`, `--show-tokens`, `--debug`, `--no-bos`.

The host expert pool must stay resident in RAM. Make sure locked memory is allowed
(`ulimit -l unlimited` or an adequate `RLIMIT_MEMLOCK`); the engine calls `mlock` and
`cudaHostRegister` on the host expert buffer and prints a warning if locking fails.

## Memory plan

Measured with `--ctx 2048` on an RTX 5080 16 GB + Ryzen 7 7800X3D + 30 GB RAM:

- Without a drafter: dense weights (dense MLPs, attention/GDP, shared experts, router,
  output head) ~2413 MiB VRAM; routed experts split across all 28 MoE layers ~12.8 GiB
  VRAM (229–231 of 512 experts per layer) and ~15.7 GiB locked host RAM.
- With `--draft`: DFlash2 weights + codebooks + KV rings ~1.1 GiB VRAM and ~12 MiB
  scratch; routed experts then use ~11.2 GiB VRAM (206–207 per MoE layer plus one
  spare swap slot per layer) and ~16.6 GiB locked host RAM. Without an explicit
  `--ram-gb`, the loader budgets all available host RAM minus a 1 GiB margin.
- KV/index caches and scratch fit in the remaining VRAM (~256 MiB reserve).
- Larger `--ctx` reduces the number of VRAM experts slightly and increases host expert
  storage correspondingly; the loader picks the split automatically within the VRAM/RAM
  budgets.
- At load time, expert weights are read with 4 O_DIRECT streaming readers (~18–24 s
  total load including dense weights, mlock and registration; loading the drafter adds
  a few seconds).

## Performance and correctness

On the RTX 5080 machine above (`nemo-bench --ctx 4096 --pp 128 --tg 128 --runs 3 --warmup 3`,
geomean over prose/code/structured):

- Plain greedy: prefill ~511 tok/s, decode ~153 tok/s (~6.5 ms/token).
- DFlash2 greedy (`--spec 3 --draft DIR`, draft-k 3): prefill ~429 tok/s, decode
  ~199 tok/s (~5.0 ms/token, ~1.30× plain), 62.1% draft acceptance, 1.45 rows/token.
  DFlash2 still clearly helps after target-model optimizations.
- Long prompt prefill (2112 tokens, sparse indexer active above top-k 2048): ~4 s,
  with output tokens matching llama.cpp.
- The tokenizer matches llama.cpp tokenization; greedy generation with and without the
  DFlash2 drafter matches the llama.cpp reference / non-speculative engine on tested
  prompts (`"Once upon a time" -n 64 --ctx 2048` matches the saved baseline), including
  long repeated-generation checks. Sampling uses the non-speculative path.
- Why decode is fast:
  - plain 1-column GEMVs run one K-unrolled kernel per weight byte (Q8_0, IQ4_XS,
    IQ2/IQ3/IQ1 formats), with same-type GDP projections batched into one launch;
  - grouped host/VRAM experts use a 4-row-per-warp 8-lane `native_gu_rows4_kernel`
    with row_dot_multi's exact reduction order, and row-dot/relu2 q8_1 fused launches;
  - multi-column verify uses int8 tensor-core IQ4_XS columns from 3 columns (draft
    head) and 4 columns (target verify), plus bitwise-equal batched IQ projections;
  - the drafter's Q8 GEMMs use plane-repacked Q8_0 weights (~840 GB/s band);
  - expert cache swaps use a spare VRAM slot and asynchronous D2H copies, while the
    14-thread host pool starts before GPU expert launches so host expert work overlaps
    the shared expert and grouped kernels; host outputs are copied in one packed H2D
    transfer and selected by mask in `latent_combine_mask`.

The cache starts with VRAM seeded by the router's static score-space bias, then promotes
repeatedly selected host experts into VRAM while evicting the least-used non-selected
resident expert. Each MoE layer keeps one spare VRAM slot: promotion copies the new blob
H2D into the spare slot and evicts the victim through an asynchronous D2H copy on the
side stream while GPU expert kernels run; every expert always remains resident in VRAM
or locked RAM.

## Design notes

- `Model::forward_rows` processes up to `kMaxRows = 8` tokens in one call and keeps
  positions/KV/GDP/index state consistent across chunks; it is used for prefill and
  speculative batch verification (`forward_verify` / `settle_verify`).
- Target block-readout taps are captured at the mixer inputs of blocks 1, 11, 20, 30
  (`x_mixer` after blocks 0, 10, 19, 29) and `h_final` after block 39. They are projected
  through the drafter's `fc` and per-layer K/V rings for every processed target token.
  Each draft block runs the 5 drafter layers with 4-tap grouped dynamic convolutions
  and the trailing full-attention layer without RoPE, then runs `row_logprobs` and the
  `CandidateSelector` linear-chain walk over `--draft-k` rows.
- Speculative verification runs the target on `[anchor, drafts...]` in one batch. GDP
  state outputs are written to a window buffer and per-row convolution/prepared inputs
  are recorded; after acceptance decisions `gdp_commit` replays only the kept prefix and
  the target KV/index caches are overwritten from the accepted position in the next
  round. Draft KV rings overwrite temporary block cells on the next block.
- Expert placement is metadata (`host_slot`, `vram_slot`, device blob table) rather than
  baked into tensors; `--vram-gb` can reserve additional device memory for other heads.
