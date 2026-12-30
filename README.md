# nemo — NemoChonk-Nano-95B-A7B inference engine

Targeted at `sm_120` **16GB** cards (**RTX 5080 16 GB**/**RTX 5070 Ti 16GB**/**RTX 5060 Ti 16GB**) with an **AVX2** CPU.

Requires at least 16GB of free RAM.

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
  --prompt-chunk 64 --runs 5 --warmup 1 --label my-change --csv perf.csv
# optional:
#   --inputs prose,code,structured
#   --prompt-chunk 1..320 (default 64)
#   --profile (cudaProfilerStart/Stop for nsys/ncu)
```

## Measured on RTX 5080 16 GB

> [!NOTE]
> BASE AVAILABLE VRAM: `16217MiB`

| configuration | weights | KV | draft rings | scratch |  free VRAM |
|---    |---:|---:|---:|---:|---:|
| ctx 8192, spec 0 | 15221.4 MiB | 72.2 MiB | 0 | 42.8 MiB | 165 MiB |
| ctx 8192, spec 7 | 14929.0 MiB | 72.2 MiB | 98.5 MiB | 165.5 MiB | 161 MiB |
| ctx 131072, spec 0 | 14135.1 MiB | 1156.0 MiB | 0 | 48.2 MiB | 163 MiB |
| ctx 131072, spec 7 | 13809.0 MiB | 1156.0 MiB | 130.5 MiB | 170.9 MiB | 157 MiB |
| ctx 262144, spec 0 | 12975.1 MiB | 2312.0 MiB | 0 | 52.2 MiB | 161 MiB |
| ctx 262144, spec 7 | 12648.9 MiB | 2312.0 MiB | 130.5 MiB | 174.9 MiB | 155 MiB |

“Free VRAM” is measured **after** the startup warmup (all runtime caches/modules loaded).

Deterministic `nemo-bench` results *(ctx 16384, pp 8192, tg 1024, spec 7, prompt chunk 64,
temp 0, median of 5 runs)*:

| input | pp tok/s | tg tok/s |
|---|---:|---:|
| prose   | 764.25 | 244.23 |
| code  | 471.40 | 194.51 |
| structured  | 501.11 | 373.09 |
| **geomean all** | **565.18** | **260.73** |
