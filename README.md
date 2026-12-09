# LocalClip Factory

Portable, local AI tool that turns long videos into captioned vertical Shorts. No subscriptions or paid APIs.
Only process videos you own or have permission to repurpose.

See `docs/ARCHITECTURE.md` for the plan. Current status: **Milestone 4 (clip production) + reworked highlight detection + desktop GUI with live output + camera-on-top layout**.

## Graphical interface

```
launch.bat            :: opens the desktop window (same as: launch.bat gui)
launch.bat gui --web  :: the older browser-based version
```

A native window (Tkinter, part of the standard Python installer; light on memory, no browser involved). **Everything the
program can do is available in it**:

| Where | What |
|---|---|
| Top bar | add a URL or choose a file, analyse after adding |
| Left panel | Analyse, Force full re-analysis, **Run a single step…** (prepare / transcribe / find clips / both, with per-run model, language and clip-count overrides and *redo*), **Remove video…** (keeps your ratings; optionally deletes files), **Detect camera**, **Adjust camera…** |
| Live | real-time output (see below) |
| Candidates | rate, select, **Produce selected…** (layout, caption style, size, skip quality review, *redo everything*), preview |
| Clips | play, open folder, copy description, approve / reject |
| Transcript | the transcript with timestamps |
| Models & tools | install tools and OpenCV, download / delete models, **Check for updates**, open the app folder, config.json, logs, clips, models |
| Settings | the everyday options |
| **Advanced** | **every** setting of config.json (84 of them) with a description, allowed range, current and default value; search, "only changed", reset to default; changes are validated before they are saved |
| Jobs | the queue: progress, results, cancel queued or running jobs, clear finished |
| Log | the log file, with a Debug logging switch |

Jobs run one at a time and can be cancelled.

The **Live** tab shows what is happening *as it happens*:

- **Model output**: the language model's text, token by token, with a heading saying which question it is answering
  ("Judging candidate 4/12 ...") and its speed in tokens/s.
- **Live transcript**: whisper's text as each segment is decoded.
- **Candidates**: each candidate appears when generated, then updates with its verdict and score; final ranks at the end.
- **Console**: the output of FFmpeg, whisper.cpp and yt-dlp, colour-coded (progress lines are condensed into the
  status line under the heading).
- **Status bar**: job progress, CPU %, RAM used, and the memory LocalClip Factory itself uses (with llama-server /
  ffmpeg shown separately), plus two small history graphs.

Previews: *Preview* cuts a small 480p copy of a candidate from the source and opens it in your default video player.
Your Good/Bad ratings on candidates and Approve/Reject on clips are stored (with a snapshot of the features the AI saw)
in the `feedback` table: the training data for improving the clip picker later.

If your Python has no Tkinter (for example the embeddable zip), the command falls back to the browser version.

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

### Camera on top (facecam detection)

For stream recordings with a webcam overlay, clips can be rendered with the **camera at the top** (full width, about 30-45% of
the short) and the game below it (whole frame on a blurred background, or zoomed with `cam_game: fill`). The camera is also
blurred inside the game picture so it does not appear twice (`cam_hide`).

```
launch.bat tools install-opencv      :: optional, once: OpenCV into tools\pylibs (about 100-200 MB on disk, Apache-2.0)
launch.bat camera <video id>         :: detect it (also happens automatically on `produce` when OpenCV is installed)
launch.bat camera <video id> --rect 0.73,0.02,0.25,0.34   :: or set the region by hand (x,y,width,height as fractions)
launch.bat camera <video id> --off   :: this video has no camera
```

In the window: *Detect camera* and *Adjust camera…* (drag a rectangle on a still frame) under the video list; *Models & tools*
has the OpenCV install button. With layout `auto` (default) the camera layout is used whenever a camera region is known;
`cam_top` forces it (and complains if there is none); `render.camera: off` ignores it. A video where one big face fills the
frame is treated as a talking head: the 9:16 crop follows the face instead.

How detection works: it samples ~24 frames, finds faces with OpenCV's Haar detector and keeps a face that stays in the same
place (the webcam overlay is static; faces in the game move). The overlay rectangle is then located from edges that stay
put in the temporal median image. It runs in a separate process, so OpenCV's memory is released afterwards. A hand-drawn
region is never overwritten by detection.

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
