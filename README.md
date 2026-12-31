# nemo — NemoChonk-Nano-95B-A7B inference engine

Targeted at `sm_120` **16GB** cards (**RTX 5080 16 GB**/**RTX 5070 Ti 16GB**/**RTX 5060 Ti 16GB**) with an **AVX2** CPU.

Requires at **~20GB of free RAM** for full context, ~16GB for small ones.

Uses the [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) model
and the [AtomicChat/NemoChonk-Nano-95B-A7B-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/main/dflash2) dflash2 head.

## Build

```bash
git submodule update --init --recursive
cmake -S . -B build
cmake --build build -j
```

### git submodules

 * [**third_party/basalt**](./third_party/basalt) ([github](https://github.com/jesdga95/basalt))
 * [**third_party/glaze**](./third_party/glaze) ([github](https://github.com/stephenberry/glaze))
 * [**third_party/asio**](./third_party/asio) ([github](https://github.com/chriskohlhoff/asio))

## Run

### chat/server

```bash
# interactive chat
./build/nemo -m model.gguf --draft "/path/to/draft"

# one-shot raw completion
./build/nemo -m model.gguf --draft "/path/to/draft" --ctx 8192 --draft-k 7 \
  -p "The capital of France is" --max-tokens 64

# OpenAI-compatible server
./build/nemo -m model.gguf --draft "/path/to/draft" --serve --host 127.0.0.1 --port 8080
```

### bench

```bash
./build/nemo-bench model.gguf --draft "/path/to/draft" --ctx 16384 --pp 8192 --tg 1024 --spec 7 \
  --runs 5 --warmup 1 --label my-change --csv perf.csv
# optional:
#   --inputs prose,code,structured
#   --profile (cudaProfilerStart/Stop for nsys/ncu)
```

## Measured on RTX 5080 16 GB

> [!NOTE]
> BASE AVAILABLE VRAM: `16217MiB`

| configuration | weights | KV | draft rings | scratch |  free VRAM | experts per layer |
|---    |---:|---:|---:|---:|---:|---:|
| ctx 8192, spec 0 | 14609.9 MiB | 72.2 MiB | 0 | 632.9 MiB | 157 MiB | 217 - 220 |
| ctx 8192, spec 7 | 14312.4 MiB | 72.2 MiB | 98.5 MiB | 746.1 MiB | 155 MiB | 202 - 204 |
| ctx 131072, spec 0 | 13465.9 MiB | 1156.0 MiB | 0 | 694.5 MiB | 155 MiB | 197 - 217 |
| ctx 131072, spec 7 | 13135.4 MiB | 1156.0 MiB | 130.5 MiB | 807.6 MiB | 155 MiB | 181 - 200 |
| ctx 262144, spec 0 | 12245.9 MiB | 2312.0 MiB | 0 | 758.5 MiB | 153 MiB | 175 - 214 |
| ctx 262144, spec 7 | 11915.4 MiB | 2312.0 MiB | 130.5 MiB | 871.6 MiB | 153 MiB | 159 - 197 |

“Free VRAM” is measured **after** the first request (all runtime caches/modules loaded).
“Experts per layer” is how many of the 512 experts of a MoE layer are in VRAM, with a full and with an empty context: the
free part of the KV memory holds experts too.

`nemo-bench` results *(ctx 262144, pp 8192, tg 1024, default options: spec 7, prompt chunk 128, prompt stream 4096;
temp 0, median of 5 runs)*:

| input | pp tok/s | tg tok/s |
|---|---:|---:|
| prose   | 3788.20 | 456.85 |
| code  | 3565.25 | 271.87 |
| structured  | 3615.09 | 746.85 |
| **geomean all** | **3654.94** | **452.68** |

> [!NOTE]
> `nemo-bench` long answers may repeat and favor drafting, so do treat these values
> as peak performance.

Realistic speed in a conversation (262144 ctx, 8 turns):

| pp tok/s | tg tok/s |
|---:|---:|
| **~2450** | **~190** |
