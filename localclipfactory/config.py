import copy
import json

from .errors import ConfigError
from .paths import Paths

DEFAULTS = {
    "version": 1,
    "limits": {"max_video_duration_s": 7200},
    "download": {"max_height": 1080, "cookies_from_browser": None},
    "preprocess": {
        "proxy_height": 480,
        "proxy_fps": 1,
        "proxy_crf": 30,
        "proxy_preset": "veryfast",
        "audio_sample_rate": 16000,
        "ffmpeg_threads": 2,
    },
    "tools": {"allow_system_tools": True},
    "whisper": {
        "release_tag": "b5907",       # pinned whisper.cpp binary release; "latest" = newest with a Windows x64 zip
        "model": "base",              # key in models.registry
        "language": "auto",           # "auto" or an ISO code such as "en", "it", "de"
        "threads": 4,                 # physical cores; do not set to 8 on a 4C/8T CPU
        "beam_size": 1,               # 1 = greedy (much faster on CPU); whisper.cpp's own default is 5 (beam search)
        "word_timestamps": True,
        "retries": 1,
    },
    "models": {"hf_endpoint": "https://huggingface.co"},
    "llm": {
        "model": "qwen2.5-1.5b",      # key in models.registry (llm kind)
        "release_tag": "b13028",      # pinned llama.cpp binary release; "latest" = newest
        "threads": 4,
        "ctx": 4096,
        "max_tokens": 900,
        "temperature": 0.2,
        "startup_timeout_s": 240,
        "request_timeout_s": 900,
    },
    "render": {
        "width": 1080, "height": 1920,   # 720x1280 renders faster
        "layout": "auto",                # auto | blur_fit | center_crop | cam_top (facecam on top, needs a detected/drawn camera)
        "camera": "auto",                # auto = use the detected / manually set facecam when there is one; off = ignore it
        "cam_game": "fit",               # cam_top: how the game is shown below the camera: fit (whole frame) | fill (zoomed)
        "cam_hide": True,                # cam_top: blur the camera in the game picture so it does not appear twice
        "crop_x": 0.5,                   # center_crop horizontal position, 0 = left edge, 1 = right edge
        "crf": 20, "preset": "veryfast",
        "pad_start_s": 0.2, "pad_end_s": 0.35,
        "audio_bitrate": "192k",
        "normalize_audio": True, "loudness_target": -14,   # single-pass loudnorm (LUFS)
        "threads": 4,
    },
    "captions": {
        "enabled": True,
        "preset": "classic",             # classic | bold | boxed | karaoke
        "font": "Arial",
        "fonts_dir": None,               # optional folder (relative to the app root) with extra .ttf/.otf files
        "size": None,                    # px at 1080x1920 (scaled for other sizes); None = preset default
        "max_chars": 22, "max_lines": 2,
        "position_y": 0.74,              # bottom edge of the caption block, as a fraction of the height
        "safe_margin_x": 0.12,           # left/right margin, fraction of the width (keeps clear of Shorts buttons)
        "word_highlight": None,          # None = preset default
        "text_color": None, "highlight_color": None, "outline_color": None,
    },
    "camera": {"samples": 24},           # frames sampled when looking for the facecam
    "metadata": {"add_shorts_tag": True, "max_hashtags": 5, "title_max": 100},
    "qc": {"enabled": True, "min_word_confidence": 0.5,
           "reject_score_max": 3, "reject_min_low": 2},   # a model REJECT needs >= reject_min_low core scores <= reject_score_max
    "highlights": {
        "min_s": 20,
        "max_s": 60,
        "preferred_s": 35,            # candidate ranges aim for this length
        "final_count": 5,             # maximum number of clips to select; fewer is fine
        "max_moments_per_window": 5,  # pass 1: moments the model may point at per transcript window
        "moment_merge_s": 20,         # moments closer than this are merged
        "variants_per_moment": 2,     # pass 2: candidate ranges built per moment
        "max_evaluations": 24,        # pass 3: LLM evaluations per video (each takes ~20-40 s on the target CPU)
        "min_score": 60,              # survivors must reach this (0-100); within 10 below = "borderline"
        "min_payoff": 6, "min_hook": 5, "min_standalone": 6,
        "window_chars": 4500,         # transcript characters per scan request (fits a 4k context)
        "window_overlap_units": 3,
        "min_speech_s": 30,           # refuse to analyse videos with less speech than this
        "max_internal_gap_s": 8.0,    # hard reject: longer silence inside a clip
        "warn_internal_gap_s": 4.0,
        "min_speech_ratio": 0.6,      # penalty below this; hard reject below 0.35
        "overlap_limit": 0.25,        # max shared fraction of the shorter clip
        "similarity_limit": 0.6,      # word-set Jaccard above this = near duplicate
    },
    "logging": {"level": "INFO"},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def validate(cfg: dict) -> None:
    """Cross-field sanity checks on a merged configuration."""
    pre = cfg["preprocess"]
    if pre["proxy_height"] < 120 or pre["proxy_fps"] <= 0:
        raise ConfigError("preprocess.proxy_height must be >= 120 and proxy_fps > 0")
    if cfg["highlights"]["min_s"] >= cfg["highlights"]["max_s"]:
        raise ConfigError("highlights.min_s must be smaller than highlights.max_s")
    r = cfg["render"]
    if r["width"] % 2 or r["height"] % 2 or r["width"] < 240 or r["height"] < 240:
        raise ConfigError("render.width and render.height must be even numbers of at least 240")


def load(paths: Paths) -> dict:
    """Load config.json merged over defaults; write the file on first run."""
    if not paths.config_file.exists():
        paths.config_file.write_text(json.dumps(DEFAULTS, indent=2) + "\n", encoding="utf-8")
        return copy.deepcopy(DEFAULTS)
    try:
        user = json.loads(paths.config_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"config.json is not valid JSON: {e}") from e
    cfg = _merge(DEFAULTS, user)
    validate(cfg)
    return cfg
