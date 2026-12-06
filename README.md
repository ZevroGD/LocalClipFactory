# LocalClip Factory

Portable, local AI tool that turns long videos into captioned vertical Shorts. No subscriptions or paid APIs.
Only process videos you own or have permission to repurpose.

See `docs/ARCHITECTURE.md` for the plan. Current status: **Milestone 4 (clip production) + reworked highlight detection + local GUI**.

## Graphical interface

```
launch.bat            :: (or: launch.bat gui) opens the app in an Edge app window / your browser
```

Everything below can be done from the GUI: add a URL or local file, analyse it (transcribe + find clips), preview
candidates against the source video, tick the ones to produce, watch the vertical clips with their title, description,
QC verdict and reasons, and approve / reject them. Models and tools can be installed from the *Models & tools* page and
the main thresholds changed on *Settings*. Jobs run one at a time and can be cancelled.

It is a small local web server on 127.0.0.1 only (random one-time token, no external assets). Keep the console
window open while using it; *Quit* stops it.

Your thumbs up/down on candidates and Approve/Reject on clips are stored (with a snapshot of the features the AI saw)
in the `feedback` table. They are the training data for the planned clip-picker improvement.

## Run (dev mode, Windows)

```
launch.bat tools install      :: downloads ffmpeg + yt-dlp into tools\ (checksum verified)
launch.bat status
launch.bat process "https://www.youtube.com/watch?v=..."
launch.bat process "C:\path\to\local video.mp4"
launch.bat videos
```

`process` downloads, probes, extracts mono 16 kHz audio and builds a 480p / 1 fps analysis proxy under
`processing/<id>/`. Re-running resumes; `--force` redoes everything. `--debug` writes full logs to `logs/`.

### Transcription (Milestone 2)

```
launch.bat tools install            :: now also installs whisper.cpp (pinned release, SHA-256 verified)
launch.bat models                   :: list models, sizes, licences
launch.bat models download base     :: shows size first, resumable, checksum verified
launch.bat models check             :: installed models vs. Hugging Face commits
launch.bat models delete tiny
launch.bat transcribe <id|URL|file> [--model base] [--language it]
```

Outputs in `processing/<id>/`: `transcript.json` (segments + word timestamps), `transcript.txt`, `transcript.srt`.
Model, language and threads are set in `config.json` (`whisper` section). Changing model or language re-runs
transcription; otherwise it is skipped. Models are stored in `models/` (manifest in `models/manifest.json`).

### Highlight detection (Milestone 3)

```
launch.bat tools install                 :: also installs llama.cpp (pinned, SHA-256 verified)
launch.bat models                        :: now lists LLMs too (default qwen2.5-1.5b, Apache-2.0, ~1 GB)
launch.bat highlights <id|URL|file> [--model qwen2.5-3b] [--count 5]
```

Needs a transcript (it runs `transcribe` first if missing). Three separate passes:

1. **Scan** - the model points at *moments* (a transcript line and a kind: joke, reveal, story climax, ...). Finding
   nothing in a stretch is normal; it is no longer forced to propose clips everywhere.
2. **Generate** - plain code builds a few candidate clips around each moment, starting and ending on natural sentence
   boundaries, within your min/max duration, and drops anything with long silences or too little speech.
3. **Evaluate** - every candidate is judged on its own by the model against a strict rubric: is there a clear
   payoff, does it work alone, is there a hook? The verdict is then verified in code (the payoff line must exist,
   sit in the second half of the clip and be supported by the transcript; scores must reach `min_payoff`,
   `min_hook`, `min_standalone` and the total `min_score`).

Survivors are ranked, overlaps removed, and at most `final_count` are selected. **If nothing clears the bar, nothing is
selected** (and `produce` says so); near misses are listed as `borderline` and can still be produced with `--clip`.
Results: `processing/<id>/candidates.json` (moments, raw verdicts, gate results, rejection reasons) and the
`candidates` table. Scores are estimated content quality, not predicted views.
`qwen2.5-3b` judges better than the default 1.5B but is under a research / non-commercial licence.

### Clip production (Milestone 4)

```
launch.bat produce <video id> [--clip c1a2b3c4] [--count 3] [--layout blur_fit|center_crop|auto]
                              [--preset classic|bold|boxed|karaoke] [--res 720] [--no-qc]
launch.bat clips <video id>        :: list produced clips with QC decisions
```

For each selected candidate: `exports/<video id>/<clip id>/` gets `clip.mp4` (9:16, H.264/AAC, loudness-normalised),
`captions.ass`, `captions.srt`, `metadata.json` (title, description, hashtags, pinned comment), `qc.json` (all
measurements, scores and reasoning) and `clip.json` (fingerprints). Rendering runs first (FFmpeg only); then the LLM is
loaded once for metadata and the QC review of all clips. Unchanged stages are skipped on re-runs.

Titles and hashtags are checked against the transcript; if the model invents content, the clip falls back to a plain
title and is flagged. QC decisions are ACCEPT / NEEDS_REVIEW / REJECT. They are suggestions, not publish approval.
Captions are plain white/yellow text with an outline; set `captions.font` in `config.json` (default Arial) and put extra
fonts in a folder referenced by `captions.fonts_dir`. Subject-/face-aware cropping is **not** implemented yet.

Tests: `python -m unittest discover -s tests -v` (needs ffmpeg).
