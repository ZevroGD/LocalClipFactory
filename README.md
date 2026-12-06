# LocalClip Factory

Portable, local AI tool that turns long videos into captioned vertical Shorts. No subscriptions or paid APIs.
Only process videos you own or have permission to repurpose.

See `docs/ARCHITECTURE.md` for the plan. Current status: **Milestone 1 (foundation)**.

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

Tests: `python -m unittest discover -s tests -v` (needs ffmpeg).
