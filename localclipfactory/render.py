"""FFmpeg clip rendering: cut -> 9:16 layout -> captions (libass) -> normalised audio -> H.264/AAC MP4.
The source file is only read. Output is written atomically."""
from pathlib import Path
from typing import Optional

from . import camera as cam_mod, media
from .errors import LCFError

LAYOUTS = ("auto", "blur_fit", "center_crop", "cam_top")


class RenderError(LCFError): pass


def pick_layout(layout: str, src_w: int, src_h: int, camera: Optional[dict] = None) -> str:
    if layout not in LAYOUTS:
        raise RenderError(f"Unknown layout '{layout}'. Available: {', '.join(LAYOUTS)}.")
    overlay = bool(camera and camera.get("found") and camera.get("mode") == "overlay")
    if layout == "auto":
        if camera and camera.get("found"):
            return "cam_top" if overlay else "center_crop"          # camera overlay -> on top; talking head -> follow the face
        return "blur_fit" if src_w / max(src_h, 1) > 0.6 else "center_crop"
    if layout == "cam_top" and not overlay:
        raise RenderError("The 'cam_top' layout needs a camera region. Detect it (install OpenCV, then use Detect camera) or draw it by hand "
                          "(Adjust camera), or choose another layout.")
    return layout


def _even(v: float) -> int:
    return max(2, int(v) // 2 * 2)


def cam_geometry(camera: dict, src_w: int, src_h: int, W: int, H: int, pad: int = 4) -> dict:
    """Pixel geometry for the 'camera on top' layout. The camera is scaled to the full width at the top; its height is
    limited to 28-46% of the short so the game below stays visible."""
    x, y, w, h = camera["rect"]
    cw = min(_even(w * src_w), src_w // 2 * 2); ch = min(_even(h * src_h), src_h // 2 * 2)
    cx = min(max(0, int(x * src_w) // 2 * 2), src_w - cw); cy = min(max(0, int(y * src_h) // 2 * 2), src_h - ch)
    bx, by = max(0, cx - pad) // 2 * 2, max(0, cy - pad) // 2 * 2                       # area to blur in the game picture
    bw = min(src_w - bx, cw + 2 * pad) // 2 * 2; bh = min(src_h - by, ch + 2 * pad) // 2 * 2
    ix, iy = max(2, round(0.012 * cw)) // 2 * 2, max(2, round(0.012 * ch)) // 2 * 2    # trim the camera's own border / game sliver
    if cw - 2 * ix >= 16 and ch - 2 * iy >= 16:
        cx, cy, cw, ch = cx + ix, cy + iy, cw - 2 * ix, ch - 2 * iy
    hc = max(int(0.28 * H), min(int(0.46 * H), round(W * ch / cw))) // 2 * 2
    return {"cx": cx, "cy": cy, "cw": cw, "ch": ch, "Hc": hc, "Hg": H - hc, "bx": bx, "by": by, "bw": bw, "bh": bh}


def build_filter(layout: str, W: int, H: int, crop_x: float, ass_rel: Optional[str], fonts_rel: Optional[str],
                 geo: Optional[dict] = None, cam_game: str = "fit", cam_hide: bool = True) -> str:
    w4, h4 = W // 4 // 2 * 2, H // 4 // 2 * 2
    blurred_bg = (f"scale={w4}:{h4}:force_original_aspect_ratio=increase,crop={w4}:{h4},gblur=sigma=6,"
                  f"eq=brightness=-0.06,scale={W}:{H},setsar=1")
    if layout == "center_crop":
        v = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
             f"crop={W}:{H}:(in_w-{W})*{crop_x}:(in_h-{H})/2,setsar=1")
    elif layout == "cam_top":
        g = geo
        parts = [f"[0:v]split=3[s1][s2][s3]",
                 f"[s1]crop={g['cw']}:{g['ch']}:{g['cx']}:{g['cy']},scale={W}:{g['Hc']}:force_original_aspect_ratio=increase,"
                 f"crop={W}:{g['Hc']},setsar=1[cam]",
                 f"[s2]{blurred_bg}[bg]"]
        src = "[s3]"
        if cam_hide:               # blur the camera inside the game picture so it does not appear twice
            r = max(2, min(20, g["bw"] // 4, g["bh"] // 4))
            parts.append(f"[s3]split[g1][g2];[g2]crop={g['bw']}:{g['bh']}:{g['bx']}:{g['by']},boxblur=luma_radius={r}:luma_power=2[blr];"
                         f"[g1][blr]overlay={g['bx']}:{g['by']}[g0]")
            src = "[g0]"
        if cam_game == "fill":
            parts.append(f"{src}scale={W}:{g['Hg']}:force_original_aspect_ratio=increase,"
                         f"crop={W}:{g['Hg']}:(in_w-{W})*{crop_x}:(in_h-{g['Hg']})/2,setsar=1[game]")
            pos = f"0:{g['Hc']}"
        else:
            parts.append(f"{src}scale={W}:{g['Hg']}:force_original_aspect_ratio=decrease,setsar=1[game]")
            pos = f"(W-w)/2:{g['Hc']}+({g['Hg']}-h)/2"
        parts.append(f"[bg][game]overlay={pos}[t]")
        v = ";".join(parts) + ";[t][cam]overlay=0:0"
    else:   # blur_fit: blurred, darkened, cropped copy as background; the full frame fitted in front
        v = (f"[0:v]split=2[a][b];[a]{blurred_bg}[bg];"
             f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease,setsar=1[fg];"
             f"[bg][fg]overlay=(W-w)/2:(H-h)/2")
    v += ",format=yuv420p"
    if ass_rel:
        opts = f"filename='{ass_rel}'" + (f":fontsdir='{fonts_rel}'" if fonts_rel else "")
        v += f",ass={opts}"
    return v + "[v]"


def render(paths, cfg, src: Path, out: Path, ss: float, dur: float, layout: str, src_w: int, src_h: int,
           ass: Optional[Path], has_audio: bool, progress=None, camera: Optional[dict] = None) -> str:
    rc, cc = cfg["render"], cfg["captions"]
    W, H = int(rc["width"]), int(rc["height"])
    layout = pick_layout(rc["layout"] if layout is None else layout, src_w, src_h, camera)
    ass_rel = ass.resolve().relative_to(paths.root).as_posix() if ass else None
    fonts_rel = None
    if cc.get("fonts_dir") and (paths.root / cc["fonts_dir"]).is_dir():
        fonts_rel = Path(cc["fonts_dir"]).as_posix()
    crop_x = rc["crop_x"]
    if camera and camera.get("found") and (camera.get("mode") == "full_frame" or layout == "cam_top"):
        face_x = cam_mod.crop_x_for(camera, src_w, src_h)
        if face_x is not None and layout == "center_crop":
            crop_x = face_x                                  # keep the speaker's face in the middle of the crop
    geo = cam_geometry(camera, src_w, src_h, W, H) if layout == "cam_top" else None
    graph = build_filter(layout, W, H, crop_x, ass_rel, fonts_rel, geo, rc.get("cam_game", "fit"), bool(rc.get("cam_hide", True)))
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
