"""FFmpeg clip rendering: cut -> 9:16 layout -> captions (libass) -> normalised audio -> H.264/AAC MP4.
The source file is only read. Output is written atomically."""
from pathlib import Path
from typing import Optional

from . import media
from .errors import LCFError

LAYOUTS = ("auto", "blur_fit", "center_crop")


class RenderError(LCFError): pass


def pick_layout(layout: str, src_w: int, src_h: int) -> str:
    if layout not in LAYOUTS:
        raise RenderError(f"Unknown layout '{layout}'. Available: {', '.join(LAYOUTS)}. "
                          f"(Subject-/face-aware cropping is not implemented yet.)")
    if layout == "auto":
        return "blur_fit" if src_w / max(src_h, 1) > 0.6 else "center_crop"
    return layout


def build_filter(layout: str, W: int, H: int, crop_x: float, ass_rel: Optional[str], fonts_rel: Optional[str]) -> str:
    if layout == "center_crop":
        v = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
             f"crop={W}:{H}:(in_w-{W})*{crop_x}:(in_h-{H})/2,setsar=1")
    else:   # blur_fit: blurred, darkened, cropped copy as background; the full frame fitted in front
        w4, h4 = W // 4 // 2 * 2, H // 4 // 2 * 2
        v = (f"[0:v]split=2[a][b];"
             f"[a]scale={w4}:{h4}:force_original_aspect_ratio=increase,crop={w4}:{h4},gblur=sigma=6,"
             f"eq=brightness=-0.06,scale={W}:{H},setsar=1[bg];"
             f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease,setsar=1[fg];"
             f"[bg][fg]overlay=(W-w)/2:(H-h)/2")
    v += ",format=yuv420p"
    if ass_rel:
        opts = f"filename='{ass_rel}'" + (f":fontsdir='{fonts_rel}'" if fonts_rel else "")
        v += f",ass={opts}"
    return v + "[v]"


def render(paths, cfg, src: Path, out: Path, ss: float, dur: float, layout: str, src_w: int, src_h: int,
           ass: Optional[Path], has_audio: bool, progress=None) -> str:
    rc, cc = cfg["render"], cfg["captions"]
    W, H = int(rc["width"]), int(rc["height"])
    layout = pick_layout(rc["layout"] if layout is None else layout, src_w, src_h)
    ass_rel = ass.resolve().relative_to(paths.root).as_posix() if ass else None
    fonts_rel = None
    if cc.get("fonts_dir") and (paths.root / cc["fonts_dir"]).is_dir():
        fonts_rel = Path(cc["fonts_dir"]).as_posix()
    graph = build_filter(layout, W, H, rc["crop_x"], ass_rel, fonts_rel)
    args = ["-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(src), "-filter_complex", graph, "-map", "[v]"]
    if has_audio:
        args += ["-map", "0:a:0"]
        if rc["normalize_audio"]:
            args += ["-af", f"loudnorm=I={rc['loudness_target']}:TP=-1.5:LRA=11"]
        args += ["-c:a", "aac", "-b:a", rc["audio_bitrate"], "-ar", "48000"]
    args += ["-c:v", "libx264", "-preset", rc["preset"], "-crf", str(rc["crf"]), "-pix_fmt", "yuv420p",
             "-movflags", "+faststart"]
    # cwd = app root so the filter graph only ever contains relative paths (no drive letters / spaces to escape)
    media._ffmpeg(paths, cfg, args, out, dur, progress, cwd=paths.root, threads=rc["threads"])
    return layout
