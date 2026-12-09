"""Every setting in config.json, described and validated, so a GUI can edit all of them safely.
`describe_all` lists them with help text; `save` validates a change set (type, range, allowed values, cross-field rules)
and writes config.json atomically; `reset` removes keys so the default applies again."""
import copy
import json
import os
import re

from . import config
from .errors import ConfigError
from .models import REGISTRY

READ_ONLY = {"version"}
SYNTHETIC = {"render.resolution"}                    # convenience key: 720 or 1080 -> render.width / render.height

ENUMS = {
    "whisper.model": [k for k, s in REGISTRY.items() if s.kind == "whisper"],
    "llm.model": [k for k, s in REGISTRY.items() if s.kind == "llm"],
    "render.layout": ["auto", "blur_fit", "center_crop", "cam_top"],
    "render.camera": ["auto", "off"], "render.cam_game": ["fit", "fill"],
    "render.preset": ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"],
    "preprocess.proxy_preset": ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"],
    "captions.preset": ["classic", "bold", "boxed", "karaoke"],
    "logging.level": ["DEBUG", "INFO", "WARNING", "ERROR"],
    "render.resolution": [720, 1080],
}
RANGES = {
    "limits.max_video_duration_s": (60, 86400), "download.max_height": (144, 4320),
    "preprocess.proxy_height": (120, 1080), "preprocess.proxy_fps": (0.1, 30), "preprocess.proxy_crf": (18, 40),
    "preprocess.audio_sample_rate": (8000, 48000), "preprocess.ffmpeg_threads": (1, 32),
    "whisper.threads": (1, 32), "whisper.beam_size": (1, 8), "whisper.retries": (0, 5),
    "llm.threads": (1, 32), "llm.ctx": (1024, 32768), "llm.max_tokens": (64, 4096), "llm.temperature": (0, 2),
    "llm.startup_timeout_s": (10, 3600), "llm.request_timeout_s": (30, 7200),
    "render.width": (240, 2160), "render.height": (240, 3840), "render.crop_x": (0, 1), "render.crf": (0, 51),
    "render.pad_start_s": (0, 5), "render.pad_end_s": (0, 5), "render.loudness_target": (-40, -5), "render.threads": (1, 32),
    "captions.size": (20, 200), "captions.max_chars": (8, 60), "captions.max_lines": (1, 4),
    "captions.position_y": (0.3, 0.95), "captions.safe_margin_x": (0, 0.4),
    "camera.samples": (6, 120), "metadata.max_hashtags": (0, 15), "metadata.title_max": (20, 100),
    "qc.min_word_confidence": (0, 1), "qc.reject_score_max": (0, 10), "qc.reject_min_low": (1, 4),
    "highlights.min_s": (5, 120), "highlights.max_s": (10, 180), "highlights.preferred_s": (10, 120),
    "highlights.final_count": (1, 20), "highlights.max_moments_per_window": (1, 12), "highlights.moment_merge_s": (0, 120),
    "highlights.variants_per_moment": (1, 3), "highlights.max_evaluations": (1, 100), "highlights.min_score": (0, 100),
    "highlights.min_payoff": (0, 10), "highlights.min_hook": (0, 10), "highlights.min_standalone": (0, 10),
    "highlights.window_chars": (800, 20000), "highlights.window_overlap_units": (0, 10), "highlights.min_speech_s": (0, 600),
    "highlights.max_internal_gap_s": (1, 60), "highlights.warn_internal_gap_s": (0.5, 60), "highlights.min_speech_ratio": (0, 1),
    "highlights.overlap_limit": (0, 1), "highlights.similarity_limit": (0, 1),
}
NULLABLE = {"download.cookies_from_browser": str, "captions.fonts_dir": str, "captions.size": int, "captions.word_highlight": bool,
            "captions.text_color": str, "captions.highlight_color": str, "captions.outline_color": str}
PATTERNS = {
    "whisper.language": (r"auto|[a-z]{2,3}", "auto or a language code such as en, de, it"),
    "captions.text_color": (r"#[0-9A-Fa-f]{6}", "a colour like #FFFFFF"), "captions.highlight_color": (r"#[0-9A-Fa-f]{6}", "a colour like #FFD400"),
    "captions.outline_color": (r"#[0-9A-Fa-f]{6}", "a colour like #000000"),
    "render.audio_bitrate": (r"\d{2,3}k", "a bitrate like 192k"),
    "models.hf_endpoint": (r"https?://[^\s]+", "a web address starting with http:// or https://"),
    "whisper.release_tag": (r"latest|[A-Za-z0-9._-]{1,30}", "a release tag or 'latest'"), "llm.release_tag": (r"latest|[A-Za-z0-9._-]{1,30}", "a release tag or 'latest'"),
    "download.cookies_from_browser": (r"[A-Za-z0-9:+._/ -]{2,80}", "a browser name such as firefox or chrome (yt-dlp syntax)"),
    "captions.fonts_dir": (r"[^<>|*?\"]{1,200}", "a folder inside the app folder, e.g. fonts"),
    "captions.font": (r"[^<>|*?\"{}\\]{1,80}", "a font name installed on this computer, e.g. Arial"),
}

HELP = {
    "limits.max_video_duration_s": "Videos longer than this many seconds are refused (saves time and disk).",
    "download.max_height": "Highest video resolution to download (pixels). 1080 is plenty for shorts.",
    "download.cookies_from_browser": "Let yt-dlp use your browser's login to open age-restricted videos (e.g. firefox). Empty = off.",
    "preprocess.proxy_height": "Height of the small analysis copy of the video (pixels).",
    "preprocess.proxy_fps": "Frames per second kept in the analysis copy.",
    "preprocess.proxy_crf": "Compression of the analysis copy: higher = smaller and rougher.",
    "preprocess.proxy_preset": "FFmpeg speed/size trade-off for the analysis copy.",
    "preprocess.audio_sample_rate": "Sample rate of the audio given to whisper (16000 is what it expects).",
    "preprocess.ffmpeg_threads": "CPU threads FFmpeg may use while preparing a video.",
    "tools.allow_system_tools": "Also use ffmpeg / yt-dlp / whisper-cli found on this computer's PATH when not in tools/.",
    "whisper.release_tag": "whisper.cpp release to install ('latest' = newest with a Windows build).",
    "whisper.model": "Transcription model: tiny is fastest, base more accurate.",
    "whisper.language": "Spoken language: auto, or a code such as en, de, it. Setting it avoids wrong auto-detection.",
    "whisper.threads": "CPU threads for transcription (use your number of physical cores, not logical).",
    "whisper.beam_size": "1 = fast greedy decoding; 5 = whisper.cpp's slower beam search, slightly more accurate.",
    "whisper.word_timestamps": "Keep word-level timing (needed for word-by-word caption highlighting and exact caption timing).",
    "whisper.retries": "How many times to retry transcription if whisper fails.",
    "models.hf_endpoint": "Where model files are downloaded from (change only for a mirror).",
    "llm.model": "Language model used to find clips and write titles. The 3B model judges better but is non-commercial only.",
    "llm.release_tag": "llama.cpp release to install ('latest' = newest).",
    "llm.threads": "CPU threads for the language model.",
    "llm.ctx": "Context window in tokens: more uses more RAM (4096 is enough).",
    "llm.max_tokens": "Longest single answer the model may write.",
    "llm.temperature": "Randomness of the model: 0 = most predictable.",
    "llm.startup_timeout_s": "How long to wait for the language model to load before giving up.",
    "llm.request_timeout_s": "How long to wait for one answer from the model.",
    "render.width": "Width of the finished short in pixels (1080 normal, 720 fast).",
    "render.height": "Height of the finished short in pixels (1920 normal, 1280 fast).",
    "render.layout": "auto picks the best layout; blur_fit, center_crop, cam_top (camera on top) force one.",
    "render.camera": "auto = use the detected / drawn camera region when there is one; off = ignore it.",
    "render.cam_game": "cam_top layout: show the whole game (fit) or a zoomed-in crop (fill) below the camera.",
    "render.cam_hide": "cam_top layout: blur the camera inside the game picture so it does not appear twice.",
    "render.crop_x": "center_crop layout: horizontal position of the crop (0 = left edge, 1 = right edge).",
    "render.crf": "Video quality: lower = better and bigger (18-23 is good).",
    "render.preset": "FFmpeg speed/size trade-off for the final video: slower = smaller file.",
    "render.pad_start_s": "Seconds added before the clip starts so no word is cut off.",
    "render.pad_end_s": "Seconds added after the clip ends.",
    "render.audio_bitrate": "Audio quality of the finished short.",
    "render.normalize_audio": "Even out loudness (single-pass loudnorm).",
    "render.loudness_target": "Target loudness in LUFS when normalising (-14 is typical for online video).",
    "render.threads": "CPU threads FFmpeg may use while rendering.",
    "captions.enabled": "Burn captions into the video (SRT/ASS files are always saved).",
    "captions.preset": "Caption look: classic, bold, boxed, or karaoke (word-by-word highlight).",
    "captions.font": "Font name; must be installed on this computer (Arial is on every Windows PC).",
    "captions.fonts_dir": "Folder inside the app folder with extra .ttf/.otf fonts. Empty = none.",
    "captions.size": "Caption font size in pixels at 1080x1920. Empty = the preset's size.",
    "captions.max_chars": "Longest caption line in characters (also limited by the safe area).",
    "captions.max_lines": "Caption lines shown at once.",
    "captions.position_y": "Where the bottom of the captions sits, as a fraction of the height (0.74 = 74% down).",
    "captions.safe_margin_x": "Left and right margin as a fraction of the width, keeps text clear of Shorts buttons.",
    "captions.word_highlight": "Highlight each word as it is spoken. Empty = the preset's choice.",
    "captions.text_color": "Caption text colour (#RRGGBB). Empty = the preset's colour.",
    "captions.highlight_color": "Colour of the highlighted word (#RRGGBB). Empty = the preset's colour.",
    "captions.outline_color": "Caption outline colour (#RRGGBB). Empty = the preset's colour.",
    "camera.samples": "How many frames are examined when looking for the webcam overlay.",
    "metadata.add_shorts_tag": "Add #Shorts to every description.",
    "metadata.max_hashtags": "Most hashtags to keep (YouTube ignores more than 15).",
    "metadata.title_max": "Longest title in characters (YouTube allows 100).",
    "qc.enabled": "Run the quality-control review after rendering.",
    "qc.min_word_confidence": "Below this average whisper confidence the clip is flagged for review (captions may be wrong).",
    "qc.reject_score_max": "A model REJECT only counts if enough of its content scores are at or below this.",
    "qc.reject_min_low": "How many content scores must be low for a model REJECT to count.",
    "highlights.min_s": "Shortest clip in seconds.",
    "highlights.max_s": "Longest clip in seconds.",
    "highlights.preferred_s": "Length candidate clips aim for.",
    "highlights.final_count": "Most clips to select per video (fewer is fine when few are good).",
    "highlights.max_moments_per_window": "Moments the model may mark per transcript section.",
    "highlights.moment_merge_s": "Moments closer than this many seconds are treated as one.",
    "highlights.variants_per_moment": "Candidate clips built around each moment.",
    "highlights.max_evaluations": "Candidates the model judges per video (each takes ~20-40 s on a laptop).",
    "highlights.min_score": "Quality bar 0-100: candidates below it are not selected; within 10 below = borderline.",
    "highlights.min_payoff": "Minimum payoff score (0-10) a candidate needs.",
    "highlights.min_hook": "Minimum hook score (0-10) a candidate needs.",
    "highlights.min_standalone": "Minimum 'works on its own' score (0-10) a candidate needs.",
    "highlights.window_chars": "Transcript characters shown to the model per request.",
    "highlights.window_overlap_units": "Transcript lines shared between neighbouring sections.",
    "highlights.min_speech_s": "Refuse to analyse videos with less speech than this many seconds.",
    "highlights.max_internal_gap_s": "A clip with a silence longer than this is rejected.",
    "highlights.warn_internal_gap_s": "A silence longer than this costs the clip points.",
    "highlights.min_speech_ratio": "Share of a clip that should be speech; below it costs points (below 0.35 rejects).",
    "highlights.overlap_limit": "Two candidates sharing more than this fraction are duplicates; the weaker is dropped.",
    "highlights.similarity_limit": "Candidates with more similar wording than this are duplicates.",
    "logging.level": "How much is written to logs/lcf.log (DEBUG records every command and line of output).",
}


def _walk(d: dict, pre: str = ""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _walk(v, pre + k + ".")
        else:
            yield pre + k, v


DEFAULT_LEAVES = dict(_walk(config.DEFAULTS))


def kind_of(key: str) -> str:
    d = DEFAULT_LEAVES.get(key)
    if key in ENUMS: return "choice"
    if key in NULLABLE: return {str: "text", int: "int", bool: "bool"}[NULLABLE[key]]
    return "bool" if isinstance(d, bool) else "int" if isinstance(d, int) else "float" if isinstance(d, float) else "text"


def describe_all(cfg: dict) -> list[dict]:
    out = []
    for key, default in DEFAULT_LEAVES.items():
        if key in READ_ONLY:
            continue
        sec, name = key.split(".")
        val = cfg[sec][name]
        item = {"key": key, "section": sec, "value": val, "default": default, "kind": kind_of(key), "help": HELP.get(key, ""),
                "choices": ENUMS.get(key), "range": RANGES.get(key), "changed": val != default}
        out.append(item)
    return out


def get(cfg: dict, key: str):
    sec, name = key.split(".")
    return cfg[sec][name]


def validate_value(key: str, value):
    """Return the cleaned value or raise ValueError(reason)."""
    if key in READ_ONLY or (key not in DEFAULT_LEAVES and key not in SYNTHETIC):
        raise ValueError("unknown setting")
    if key in NULLABLE and (value is None or value == ""):
        return None
    if key in ENUMS:
        opts = ENUMS[key]
        if isinstance(opts[0], int) and isinstance(value, str) and value.isdigit():
            value = int(value)
        if value not in opts or isinstance(value, bool):
            raise ValueError("must be one of: " + ", ".join(map(str, opts)))
        return value
    default = DEFAULT_LEAVES.get(key)
    want = NULLABLE.get(key) or type(default)
    if want is bool:
        if not isinstance(value, bool): raise ValueError("must be on or off")
        return value
    if want in (int, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (want is int and isinstance(value, float) and not value.is_integer()):
            raise ValueError("must be a whole number" if want is int else "must be a number")
        value = int(value) if want is int else float(value) if isinstance(default, float) else value
        lo, hi = RANGES.get(key, (None, None))
        if lo is not None and not lo <= value <= hi:
            raise ValueError(f"must be between {lo} and {hi}")
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError("must be text")
    value = value.strip()
    pat = PATTERNS.get(key)
    if pat and not re.fullmatch(pat[0], value):
        raise ValueError("must be " + pat[1])
    return value


def _read_raw(paths) -> dict:
    try:
        return json.loads(paths.config_file.read_text("utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as e:
        raise ConfigError(f"config.json is not valid JSON: {e}")


def _write(paths, raw: dict) -> None:
    merged = config._merge(config.DEFAULTS, raw)
    config.validate(merged)                                  # cross-field rules, before anything is written
    tmp = paths.config_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, paths.config_file)


def save(paths, body: dict) -> list[str]:
    """Validate and apply {key: value}; returns the keys written. Raises ValueError("Invalid setting: key - reason")."""
    if not isinstance(body, dict) or not body:
        raise ValueError("Nothing to save.")
    clean = {}
    for k, v in body.items():
        try:
            clean[k] = validate_value(k, v)
        except ValueError as e:
            raise ValueError(f"Invalid setting: {k} - {e}")
    raw = copy.deepcopy(_read_raw(paths))
    for k, v in clean.items():
        if k == "render.resolution":
            raw.setdefault("render", {}).update(width=int(v), height=1280 if int(v) == 720 else 1920)
            continue
        sec, name = k.split(".")
        raw.setdefault(sec, {})[name] = v
    try:
        _write(paths, raw)
    except ConfigError as e:
        raise ValueError(f"Invalid setting: {e}")
    return list(clean)


def reset(paths, keys: list[str]) -> list[str]:
    """Remove keys from config.json so their defaults apply again."""
    raw = copy.deepcopy(_read_raw(paths))
    done = []
    for k in keys:
        if k not in DEFAULT_LEAVES or k in READ_ONLY:
            raise ValueError(f"Invalid setting: {k} - unknown setting")
        sec, name = k.split(".")
        if name in raw.get(sec, {}):
            del raw[sec][name]; done.append(k)
        if sec in raw and not raw[sec]:
            del raw[sec]
    _write(paths, raw)
    return done
