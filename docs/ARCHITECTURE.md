# LocalClip Factory - architecture review and plan

Status: Milestones 1-3 implemented (M3 tested with a fake LLM server and a mock model host; real llama.cpp/Qwen not yet run on the target machine) (M2: whisper.cpp subprocess, model manager; tested against a mock model host and a fake whisper-cli; real whisper-cli/HF not yet exercised on Windows). Milestone 1 implemented and tested on Linux (ffmpeg pipeline, DB, resume, relocation).
Not yet tested on Windows 11 or against live YouTube: see "Unverified" below.
Figures marked ~ are estimates from general knowledge of these tools, not measurements on a Ryzen 5 3500U.

## 1. Risks and unrealistic assumptions in the spec

| Risk | Why it matters | Decision |
|---|---|---|
| PyInstaller/Nuitka exe | Frequent antivirus false positives; huge bundles; fragile with native deps | Ship an embeddable Python runtime in `runtime/` + `launch.bat`. Same portability, no freezing. |
| llama-cpp-python | Needs a C++ compiler on Windows unless a matching wheel exists | Use prebuilt `llama-server.exe` / `llama-cli.exe` from llama.cpp releases, called as a subprocess. Same for `whisper-cli.exe`. |
| Vega 8 GPU acceleration | Shares system RAM with the CPU; Vulkan builds often give little or no gain and can cost stability | CPU (AVX2) by default. Vulkan is opt-in and benchmarked, never assumed. |
| 8 GB RAM, Windows 11 | OS + browser leave ~4-5 GB usable | One AI model resident at a time; LLM context capped (~4k); FFmpeg limited to 2 threads while an AI job runs. |
| 1.5-3B LLM quality | Small models produce weak "virality" judgments and sometimes bad JSON | Constrain output with a JSON schema/grammar in llama.cpp, validate in Python, retry once, and let deterministic checks (duration, silence, overlap, sentence boundaries) make the final cut. Scores are labelled "estimated quality", not predicted views. |
| Vision-language model | Extra model, extra RAM, slow on CPU | Deferred; transcript-only path stays complete. Optional later, candidate frames only. |
| Face-aware reframing | OpenCV adds a large dependency | Milestone 4 starts with center crop + blurred-background; face detection optional via a small ONNX/Haar model. |
| Auto-publishing | Upload quota is limited and OAuth apps start in unverified/testing mode (uploads may be forced private) | Manual approval first; check current API quota/audit rules before Milestone 5. |
| Rights | Spec says only process videos you own or may repurpose | `process` prints a reminder; no bypass features. |
| Stability of tool download URLs | FFmpeg/yt-dlp URLs and checksum formats change | Checksum-verified download, URLs in one place (`tools.py`). |

## 2. Initial model choices (to be verified in Milestones 2-3)

| Role | Choice | Approx. file / RAM |
|---|---|---|
| Transcription (default) | whisper.cpp `ggml-base` multilingual (q5_1 if quality is acceptable) | ~140 MB (~60 MB q5_1) / ~0.4-0.5 GB |
| Transcription (fallback) | `ggml-tiny` | ~75 MB / ~0.3 GB |
| Transcription (English-only option) | `ggml-base.en` | ~140 MB / ~0.4-0.5 GB |
| LLM (default, changed in M3) | Qwen2.5-1.5B-Instruct Q4_K_M GGUF, Apache-2.0 | ~0.95 GB / ~1.5-2 GB at 4k ctx |
| LLM (better quality, optional) | Qwen2.5-3B-Instruct Q4_K_M, Qwen-Research licence (non-commercial) | ~2.1 GB / ~2.5-3 GB |

Revisions are pinned in a model registry with SHA-256 and licence fields. Verify the current licence and best
available small model at implementation time; this space changes quickly.

## 3. Realistic timings (estimates, to be benchmarked)

- Download: network-bound. Proxy + audio extraction: ~0.05-0.15x realtime (a 30 min video in a few minutes).
- whisper base on 4 cores: roughly 0.2-0.5x realtime (30 min audio: ~6-15 min).
- LLM 3B Q4 on this CPU: generation ~3-6 tok/s, prompt ~20-50 tok/s. A 30 min transcript chunked into windows: ~10-25 min.
- Render 1080x1920 libx264 `veryfast`: ~0.5-1x realtime (45 s clip: ~1 min), plus caption burn-in.
- Overall: expect ~0.5-1.5x the source duration end to end. Run it overnight/in the background.

## 4. Module structure

```
localclipfactory/
  paths.py      app root + relocatable path handling (DB stores relative paths)
  config.py     defaults merged with config.json
  db.py         SQLite schema, crash recovery
  proc.py       subprocess streaming (full output to log only)
  tools.py      locate / install ffmpeg, ffprobe, yt-dlp (checksum verified)
  media.py      ffprobe, audio extraction, analysis proxy (atomic writes)
  downloader.py yt-dlp metadata + download + error classification
  pipeline.py   resumable stages
  cli.py        argparse CLI
  (later) models.py transcribe.py highlights.py render.py captions.py qc.py monitor.py publish.py scheduler.py
```

Dependency strategy: standard library only in Milestone 1; external binaries (ffmpeg, yt-dlp, whisper.cpp,
llama.cpp) live in `tools/`. Licences: FFmpeg essentials build (GPL), yt-dlp (Unlicense), whisper.cpp / llama.cpp (MIT).

## 4a. Design rules in code

- Stage = (video, name) row; done only if the output file still exists; `running` rows become `failed` after a crash.
- Outputs are written to `*.part` then renamed, so a crash never leaves a half file that looks complete.
- Sources are never modified; local files are copied into `downloads/<id>/`.
- DB paths are relative to the app root; tested by copying the whole folder elsewhere.

## 5. Changes that improve the plan

1. Subprocess binaries instead of Python bindings (portability, crash isolation, memory freed when the process exits).
2. Embedded Python instead of a frozen exe.
3. Schema-constrained LLM output plus deterministic selection, so the model proposes and code decides.
4. Single "heavy AI slot" in the scheduler; FFmpeg jobs run beside it only if free RAM allows.

## Unverified (needs your Windows machine)

- `tools install` (FFmpeg/yt-dlp download and checksum matching).
- Live YouTube download and error classification (private/age-restricted/deleted messages).
- Behaviour on paths with spaces on Windows (tested on Linux with a space in the path).

## Milestone 2 notes

- whisper.cpp binaries: GitHub releases tagged `v*` currently carry no assets; Windows builds are attached to the
  `bNNNN` tags. `whisper.release_tag` pins one (default `b5907`); the zip is verified against GitHub's SHA-256 digest.
  The x64 build ships several `ggml-cpu-*.dll` variants and picks the best for the CPU at runtime.
- Model integrity: SHA-256 from Hugging Face's `X-Linked-Etag` header; resolved commit recorded in `models/manifest.json`.
  Registry revisions are `main` until a commit hash is pinned in `models.py` (to be done once verified on the target machine).
- Transcript schema (`transcript.json`): `segments[] = {start, end, text, words[] = {word, start, end, p}}`, seconds
  relative to the original video.

## Milestone 3 notes

- Why the default LLM changed: the 3B Qwen2.5 model is released under a research / non-commercial licence, which is a
  problem if the clips are monetised. The 1.5B model is Apache-2.0. The 3B stays available via `--model qwen2.5-3b`.
- llama.cpp runs as `llama-server` on 127.0.0.1 (random port), one request at a time, started per run and killed
  afterwards. Output is JSON-schema constrained *and* validated; invalid output gets one retry at temperature 0.
- The model proposes ranges of numbered transcript lines (never timestamps). Timestamps come from the transcript.
- Deterministic stage: non-speech/repeat filtering, duration fitting to whole lines, timestamp validity, audio present,
  silence inside the clip, start/end heuristics (English-only for "mid-thought" starts), overlap and near-duplicate removal.
- Score = weighted model scores (0-100) minus deterministic penalties. Candidate status: selected / reserve / dropped / rejected.
- Number of candidates depends on how much speech exists; the 15-20 target is a goal, not guaranteed.
