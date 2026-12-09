# LocalClip Factory - architecture review and plan

Status: Milestones 1-4 implemented (M4 tested on Linux with real FFmpeg renders and a fake LLM server; not yet run on Windows with the real model) (M3 tested with a fake LLM server and a mock model host; real llama.cpp/Qwen not yet run on the target machine) (M2: whisper.cpp subprocess, model manager; tested against a mock model host and a fake whisper-cli; real whisper-cli/HF not yet exercised on Windows). Milestone 1 implemented and tested on Linux (ffmpeg pipeline, DB, resume, relocation).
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

## Milestone 4 notes

- Pipeline: render all selected clips (FFmpeg only) -> start the LLM once -> metadata + QC for all clips -> stop the LLM.
  A heavy AI model and heavy FFmpeg work never run at the same time.
- Layouts: `blur_fit` (blurred, darkened background + the full frame in front; nothing is cropped) and `center_crop`
  (with `render.crop_x`). `auto` picks blur_fit for landscape sources. Face/subject-aware crop is deliberately absent
  until it can be done properly (no placeholder).
- Captions: words come from the transcript (never regenerated by the LLM); line length is derived from the safe-area
  width and font size; ASS for rendering, SRT saved beside it. libass is invoked with paths relative to the app root
  (the FFmpeg process runs with that as its working directory) to avoid Windows drive-letter/space escaping.
- Metadata grounding: content words of title/summary must appear in the transcript or the source title/channel;
  one retry, then a deterministic fallback with a flag. Hashtags not related to the content are dropped.
  The description always credits the source video.
- QC = deterministic measurements (resolution, duration, audio level/silence/clipping, black frames, tail loudness,
  caption safe area and speed, transcript confidence, highlight penalties) + a model review that may REJECT. Hard failure
  or model rejection -> REJECT; any soft flag -> NEEDS_REVIEW; otherwise ACCEPT. Everything is saved in `qc.json`.
- Fingerprints (`clip.json`): render depends on range, render/caption settings, transcript and source; metadata on the
  clip text, titles and model; QC on render + metadata. Changing the caption preset re-renders and re-runs QC only.
- Whisper default changed to greedy decoding (`whisper.beam_size = 1`); whisper.cpp's own default is beam search (5),
  which is much slower on a CPU like the 3500U.

## Making the highlight picker better ("training")

Fine-tuning a model on this laptop is not realistic. Practical options, in order of effort:
1. Prompt/score improvements and a stronger model (`--model qwen2.5-3b`) for highlight picking.
2. Record your approve/reject decisions per clip (Milestone 5 `review`) and use them as few-shot examples in the prompt.
3. Train a small local re-ranker (logistic regression) on those decisions using features we already store
   (speech ratio, pauses, duration, model scores, caption speed, confidence). Needs roughly 50+ labelled clips.

## Highlight detection v2 (scan / generate / evaluate)

Motivation: a real 20-minute run showed that asking a 1.5B model for clips in every window produced uniform 7-9 scores,
boilerplate reasons and several weak clips. Changes:
- The model no longer *invents clip ranges*; it only points at moments (recall-oriented, zero allowed).
- Candidate ranges are built deterministically around moments (natural boundaries, duration limits, hard checks first),
  so the LLM budget is spent only on plausible clips (`highlights.max_evaluations`, strongest moments first).
- Each candidate gets its own evaluation call with a strict rubric (reasoning fields first, scores after). Verifiable
  claims are verified: payoff line in the second half, payoff text grounded in the transcript, hook line in the first
  lines, score thresholds. A model that says KEEP but fails a gate is overruled.
- "Borderline" = failed only on score thresholds and within 10 points of `min_score`. Nothing selected is allowed.
- `candidates.json` (schema 2) keeps moments, raw evaluations and gate results: this is the training signal for the
  planned feedback system (your approve/reject decisions can be matched to these features).
- Limits: a 1.5B model is still a weak judge; thresholds are untuned guesses until tested on real videos. Expect
  to adjust `min_score`/`min_payoff` after looking at a few runs, or use `--model qwen2.5-3b`.

## GUI

- `localclipfactory/gui/`: stdlib `http.server` on 127.0.0.1 (random port fallback), single-file front end (no CDN, no
  build step; works with the embeddable Python, which has no Tk). Opens as an Edge `--app=` window on Windows.
- Security: per-run random token delivered once in the URL and stored as an HttpOnly SameSite=Strict cookie; Host and
  Origin checks; JSON-only POST bodies; strict id regexes and a file allow-list for media (no path traversal); all
  dynamic text is HTML-escaped on the page (transcripts are untrusted input).
- Jobs: one worker thread runs jobs strictly one at a time; cancelling kills the running child processes and the
  llama-server. Model downloads are explicit (size and licence note are shown, then queued ahead of the analysis job).
- Feedback: `feedback` table (video, candidate/clip, verdict, note, JSON snapshot of the features at rating time).
- QC policy change (found on a real run where all 5 clips were rejected): a model REJECT is now final only if at least
  two of its core scores are <= 3; otherwise the clip becomes NEEDS_REVIEW with the model's concerns. The model is told
  not to judge audio or caption speed and is not asked to judge a fallback title. `produce` refuses a candidates.json
  written by the old clip finder (schema 1).

## Bug fix: `[_TT_374]` in captions

whisper.cpp emits timestamp tokens such as `[_TT_374]` inside each segment's token list (with offsets). The filter that
dropped special tokens used the pattern `[_..._]`, which matches `[_BEG_]` but not `[_TT_374]` (it ends in a digit, not
`_`), and the test data gave special tokens no offsets, which hid the problem. Such a token was then glued onto the
previous word or shown as its own word.
- `textclean.py` now recognises every `[_..._]` / `<|...|>` token and strips them anywhere in a string.
- Applied when transcribing, and again when reading words for captions and segments for highlights, so transcripts written
  by older versions are repaired without re-transcribing.
- `RENDER_VERSION` is part of the render fingerprint, so `produce` re-renders existing clips once with clean captions.

## Desktop GUI and live output

- `ui/app.py` is a Tkinter window (stdlib; ~30-50 MB instead of a browser's few hundred). It talks to `core.App`
  directly (same code as the web GUI, no HTTP). The browser GUI remains as `gui --web`.
- `live.py` is an event hub (`console lines`, `segment`, `task`, `llm_start/token/llm_end`, `moments`, `candidate`,
  `clip`, `job_start/job_end`). Publishers never block; the window drains its queue every 60 ms and batches tokens.
- Sources: `proc.run` publishes every output line of FFmpeg / whisper-cli / yt-dlp; `transcribe` parses whisper's
  `[hh:mm:ss.mmm --> ...] text` lines into `segment` events (whisper flushes them as decoded); `LlamaServer.chat`
  now streams (`stream: true`, SSE) and publishes tokens, with a fallback for servers that answer with plain JSON;
  `highlights.analyse` publishes moments and every candidate update; `Pipeline` sets task labels.
- `metrics.py`: system CPU % (GetSystemTimes / /proc/stat), RAM (GlobalMemoryStatusEx / meminfo) and per-process
  memory (GetProcessMemoryInfo / /proc), summed over this process and its active child processes.
- Packaging note (Milestone 6): the Windows *embeddable* Python has no Tk. Either copy `tcl/`, `tkinter/`, `_tkinter.pyd`,
  `tcl86t.dll`, `tk86t.dll` from a full Python install into `runtime/`, or ship the web GUI as the fallback.
- Tested on Linux under a virtual display (layout checked by screenshots) and with unit tests. Not yet run on Windows:
  the Windows-specific parts are DPI awareness, the process-memory / CPU ctypes calls, and `os.startfile` for previews.

## Camera detection and the camera-on-top layout

- Optional dependency: OpenCV (headless 4.x) + numpy, installed on demand into `tools/pylibs` with pip (inside the app
  folder, no admin). Never imported by the main program: `camdetect.py` runs as a separate process (OpenCV's ~100 MB is
  freed afterwards; crashes and cancellation are isolated). `camera.available()` runs a probe in a subprocess (cached) and
  also checks that the face model can be loaded, because OpenCV 5 builds may not ship it (found when testing).
- Face detector: Haar `frontalface_alt2` (bundled with OpenCV 4, no download, no extra licence). Weaker than modern
  detectors (side views, glasses, dim light, tiny faces, avatars/VTubers are missed), so detection is a proposal: the GUI
  lets you draw the rectangle yourself and a hand-drawn region is never overwritten. YuNet would be better but its model file
  is stored via Git LFS (not fetchable from raw GitHub); a later upgrade.
- Method: sample ~24 frames (960 px wide); cluster face boxes; the camera is a cluster seen in >= 30% of frames whose centre
  stays within 4% of the frame width (a streamer's overlay is static, in-game faces move). Rectangle: from the temporal
  *median* image (moving game content cancels out), for each side take the strongest line that is an edge along >= 70% of
  its length (ties: outermost, so a drawn border is included), else the frame border, else an expanded face box. Edge
  threshold adapts to grainy footage. One big face / a rectangle over 55% of the frame = talking head: 9:16 crop follows the face.
- Layout `cam_top`: camera crop scaled to full width (height clamped to 28-46% of the short), game below (fit on a blurred
  background, or fill/zoomed), camera blurred inside the game picture; the camera crop is trimmed ~1.2% to drop its border
  and any game sliver. Camera data (`camera.json`) is part of the render fingerprint, so moving the region re-renders only
  the affected clips; RENDER_VERSION is now 3.
- Tested: pure analysis on synthetic frames (decoy faces, edge inside the camera picture, corner overlay, grainy game,
  talking head), real renders with pixel checks, and the real detector on a public-domain portrait (NASA, IoU > 0.85)
  composited onto a noisy 'game'. Not tested on real stream footage or on Windows.

## GUI completeness

- `settings.py` describes and validates every key of config.json (type, allowed values, range, pattern, help text; a test
  fails if a new setting has no help text). Saving checks everything first (including cross-field rules such as
  min clip length < max) and writes atomically, so a bad change never corrupts config.json. Hand-written extra keys in the
  file are preserved. "Reset to default" removes the key.
- `core.run_step` runs one step with per-run overrides (`prepare`, `transcribe`, `highlights`, `analyse`);
  `Pipeline.reprocess` redoes preparation for a known video (using our copy when a local original has moved).
- Removing a video hides it and deletes its derived rows; ratings (training data) are kept. Files are only deleted if the
  user asks, and the user's own original file is never touched.
- The browser GUI (`gui --web`) was not extended with these controls; the desktop window is the complete interface.
- Still not features anywhere (so not in the GUI): editing titles / captions / clip boundaries by hand, channel monitoring,
  publishing to YouTube (Milestone 5).
