# LocalClip Factory

Portable, local AI tool that turns long videos into captioned vertical Shorts. No subscriptions or paid APIs.
Only process videos you own or have permission to repurpose.

See `docs/ARCHITECTURE.md` for the plan. Current status: **Milestone 3 (highlight detection with a local LLM)**.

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

Needs a transcript (it runs `transcribe` first if missing). The model is started as a local server on 127.0.0.1 for the
run and stopped afterwards. Results: `processing/<id>/candidates.json` and the `candidates` table, including rejected
and dropped candidates with reasons. Scores are estimated content quality, not predicted views.
`qwen2.5-3b` is better but is under a research / non-commercial licence.

Tests: `python -m unittest discover -s tests -v` (needs ffmpeg).
