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
    "highlights": {
        "min_s": 20,
        "max_s": 60,
        "final_count": 5,
        "target_candidates": 15,      # goal; the real number depends on how much usable speech there is
        "max_clips_per_window": 4,
        "window_chars": 4500,         # transcript characters per LLM request (fits a 4k context)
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
    pre = cfg["preprocess"]
    if pre["proxy_height"] < 120 or pre["proxy_fps"] <= 0:
        raise ConfigError("preprocess.proxy_height must be >= 120 and proxy_fps > 0")
    return cfg
