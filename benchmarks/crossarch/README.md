# Cross-architecture runs

One folder per machine and setting, made with `python -m qcml.bench.crossarch run`
(guide: "Cross-architecture benchmark"). `result.json` is kept because the paper cites
it; `checkpoint.jsonl` is not. Never edit a result: run again into a new folder.

Merge them: `python -m qcml.bench.crossarch compare benchmarks/crossarch/*/result.json`

| folder | machine | threads | size | qcml commit | status |
| --- | --- | --- | --- | --- | --- |
| `apple-m3-pro-1t` | Apple M3 Pro, macOS, arm64 Python 3.13, battery | 1 | medium | `eb640a4` + the next commit | **provisional**: busy machine |
| `apple-m3-pro-all` | the same | all | medium | `eb640a4` + the next commit | **provisional**: busy machine |

Provisional means the numbers (`digest`) are good, because every machine must agree on
them, but the timings are not: the machine was busy (load 2 to 3 per core, from Spotlight
and other programs) and on battery, which each result records. Do not quote these
timings in the paper. Run again on an idle computer with power, e.g.
`--wait-idle 900`, into a new folder, and replace the row above.
