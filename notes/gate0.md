# Gate 0 — real vLLM automatic prefix caching

Status: in progress

## Host

- Run date: 2026-12-01
- OS: macOS 26.7.3 (25G342), arm64
- Chip: Apple M3 Max
- Memory: 64 GiB unified memory
- Project Python: 3.12.16 (managed by uv)
- System Python: 3.15.2
- uv: 0.13.6
- Xcode: `/Applications/Xcode.app/Contents/Developer`
- Apple Clang: 21.0.0 (clang-2100.1.1.101)
- vLLM revision: pending source checkout
- Model: `Qwen/Qwen2.5-0.5B-Instruct`, revision pending download

## Build and serve

Exact commands, versions, startup configuration and logs will be recorded after the source build.

## Evidence

Request, prefix-cache metric deltas and client-observed TTFT will be recorded in
`results/gate0.json`.

## Limitations

The official macOS CPU backend is experimental. This machine has no NVIDIA GPU; all results use
shared Apple Silicon CPU and unified memory.
