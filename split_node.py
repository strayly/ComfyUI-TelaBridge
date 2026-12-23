"""TelaBridge：段参数 / 拼接 / 长视频按秒切 / 存片播放。

全部自带，不依赖 ComfyUI-H3Bridge（原生 H3 那一套留在那边）。
对外是独立的节点、独立的类型名 TELASEG / TELABRIDGE / TELASPLIT。
"""
import os
import subprocess
import tempfile
import time
import wave

import numpy as np

import folder_paths

from .nodes import (FFMPEG, FFPROBE, _run, probe_fps, probe_video, video_path,
                    _require_local_file, safe_subdir, safe_name, output_dir)
from .base_nodes import snap_len, snap_guide, ENGINE_FPS


def _video_out(path):
    from comfy_api.input_impl import VideoFromFile
    return VideoFromFile(path)


# ---------------------------------------------------------------- 段参数 / 拼接

from .base_nodes import TelaConcat, TelaSegSize

_SEG = {"TelaSegSize": TelaSegSize, "TelaConcat": TelaConcat}
_SEG_NAMES = {
    "TelaSegSize": "TelaBridge Segment Size (duration + guide frames -> W/H/frames)",
    "TelaConcat": "TelaBridge Concat (A + middle + B, or extend A)",
}


# ---------------------------------------------------------------- 长视频按秒切


def _has_audio(path):
    path = _require_local_file(path, "视频")
    out = _run([FFPROBE, "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=index", "-of", "csv=p=0", path]).decode().strip()
    return bool(out)


def cut_frames(src, dst, t0, t1, audio, fps):
    """按秒切 [t0, t1)，顺手重采样到 fps（fps 与源一致时等于原样切）。"""
    keep = max(0.0, t1 - t0)
    vf = "trim=start=%.6f:end=%.6f,setpts=PTS-STARTPTS,fps=%g" % (t0, t1, float(fps))
    if audio:
        fc = ("[0:v]%s[v];"
              "[0:a]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS[a]" % (vf, t0, t1))
        maps = ["-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "192k", "-ac", "2"]
    else:
        fc = "[0:v]%s[v]" % vf
        maps = ["-map", "[v]", "-an"]
    _run([FFMPEG, "-y", "-v", "error", "-i", src, "-filter_complex", fc, *maps,
          "-r", "%.6f" % float(fps), "-fps_mode", "cfr",
          "-c:v", "libx264", "-crf", "16",
          "-preset", "veryfast", "-movflags", "+faststart", "-t", "%.6f" % keep, dst])
    return dst


def _write_wav(path, waveform, sample_rate):
    wav = waveform
    if wav.dim() == 3:
        wav = wav[0]
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    wav = wav.detach().cpu().float().clamp(-1, 1).numpy()
    ch, n = wav.shape
    pcm = (wav.T * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(ch)
        f.setsampwidth(2)
        f.setframerate(int(sample_rate))
        f.writeframes(pcm.tobytes())


class TelaBridgeSplit:
    """长视频 → 前段 / 后段（中间按秒挖掉一块留给生成）。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segment": ("H3SEG,TELASEG", {"tooltip": "From Segment Size. When its duration is 0, the cut points below decide the hole length."}),
                "video": ("VIDEO", {"tooltip": "Pick the full clip with LoadVideo. A starts at 0s, B runs to the end."}),
                "start_seconds": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 600.0, "step": 0.1,
                                            "tooltip": "Where the middle segment (the part to regenerate) starts, in seconds."}),
                "end_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.1,
                                          "tooltip": "Where it ends. With segment duration 0, hole length = end - start; "
                                                     "with a fixed duration leave 0 here (end = start + duration)."}),
            },
            "optional": {
                "output_subfolder": ("STRING", {"default": "_split",
                                                "tooltip": "Subfolder under ComfyUI/output for the cut A/B clips."}),
                "dry_run": ("BOOLEAN", {"default": False,
                                        "tooltip": "Report cut points and frame numbers without writing files."}),
            },
        }

    RETURN_TYPES = ("TELASPLIT", "INT", "STRING")
    RETURN_NAMES = ("split_pack", "middle_frames", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def run(self, segment, video, start_seconds=6.0, end_seconds=0.0,
            output_subfolder="_split", dry_run=False):
        seg = segment or {}
        if "total" not in seg:
            raise RuntimeError("segment is empty - connect the pack output of the Segment Size node.")
        src = video_path(video, "video")
        if not src or not os.path.isfile(src):
            raise RuntimeError("video is empty - pick a clip with LoadVideo.")

        # 切点按「秒」算；A/B 用源片自己的帧率（源 30 就 30、源 24 就 24，不做任何降帧/去重）
        src_fps = probe_fps(src)
        n, sw, sh = probe_video(src)
        dur = n / src_fps if src_fps > 0 else 0.0
        out_fps_cfg = int(seg.get("out_fps", 0) or 0)
        target_fps = float(out_fps_cfg) if out_fps_cfg > 0 else float(src_fps)
        target_fps = max(1.0, min(120.0, target_fps))
        base_fps = target_fps
        if out_fps_cfg > 0 and abs(target_fps - src_fps) >= 0.05:
            fps_note = ("source %.2ffps -> forced %g fps, A/B are converted while cutting\n"
                        % (src_fps, target_fps, target_fps))
        else:
            fps_note = "source %.2ffps, A/B are cut without re-encoding\n" % src_fps

        t0 = max(0.0, float(start_seconds))
        t1_cfg = float(end_seconds or 0)
        sec_cfg = float(seg.get("sec", 0) or 0)
        auto_sec = bool(seg.get("auto_sec", sec_cfg <= 0.0))
        if auto_sec:
            # 段参数时长=0：空洞长度 = 结束点 − 起始点
            if t1_cfg <= t0:
                raise RuntimeError("With segment duration 0 (cut-point mode), end_seconds must be larger than start_seconds.")
            seg_sec = t1_cfg - t0
            t1 = t1_cfg
            sec_source = "from cut points (%.2f -> %.2f)" % (t0, t1)
        else:
            seg_sec = sec_cfg
            t1 = t0 + seg_sec
            sec_source = "from segment duration %.2fs" % seg_sec
        if seg_sec <= 0:
            raise RuntimeError("Middle segment duration is 0: set a duration, or move end_seconds past start_seconds.")

        n_guide = snap_guide(int(seg.get("n_guide", 5) or 5))
        total = snap_len(int(round(seg_sec * ENGINE_FPS)) + 2 * n_guide)
        if total < 2 * n_guide + 1:
            total = snap_len(2 * n_guide + 18)
        total = min(total, 3600)

        if t0 * target_fps < 1:
            raise RuntimeError("start_seconds %.2f is too early: the front part needs at least 1 frame." % t0)
        if t1 >= dur:
            raise RuntimeError(
                "Cut point out of range: the clip has %d frames (%.2fs @%.2ffps), the middle segment starts at %.2fs "
                "and takes %.2fs, which leaves nothing for B. Move the start earlier, pull the end in, "
                "or shorten the segment duration."
                % (n, dur, src_fps, t0, seg_sec))

        a_frames = int(round(t0 * base_fps))
        b_frames = int(round((dur - t1) * base_fps))
        seg_out = {**seg, "total": total, "sec": seg_sec, "n_guide": n_guide, "auto_sec": False}
        head = fps_note + (
            "source: %s  %d frames (%.2fs, container %.2ffps) %dx%d\n"
            "front A : 0 - %.2fs (%d frames @%g)\n"
            "gap     : %.2f - %.2fs (%s, Tela generates %d frames = %.2fs) <- regenerated by Tela\n"
            "back  B : %.2f - %.2fs (%d frames @%g)\n"
            % (os.path.basename(src), n, dur, src_fps, sw, sh,
               t0, a_frames, base_fps,
               t0, t1, sec_source, total, seg_sec,
               t1, dur, b_frames, base_fps)
        )
        if dry_run:
            return ({"a_path": "", "b_path": "", "src_fps": src_fps,
                     "out_fps": int(seg.get("out_fps", 0) or 0),
                     "seg": seg_out, "total": total, "w": seg.get("w"), "h": seg.get("h"),
                     "n_guide": n_guide,
                     "report": head + "(dry run, nothing written)"},
                    total,
                    head + "(dry run, nothing written)")

        sub = safe_subdir(output_subfolder, "_split")
        out_root = output_dir(sub, "_split")
        base = os.path.splitext(os.path.basename(src))[0]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        a_dst = os.path.join(out_root, "%s_A_%s.mp4" % (base, stamp))
        b_dst = os.path.join(out_root, "%s_B_%s.mp4" % (base, stamp))
        audio = _has_audio(src)
        cut_frames(src, a_dst, 0.0, t0, audio, base_fps)
        cut_frames(src, b_dst, t1, dur, audio, base_fps)

        report = head + "A -> %s\nB -> %s\naudio: %s" % (
            os.path.basename(a_dst), os.path.basename(b_dst), "kept" if audio else "source has no audio track")
        print("[TelaBridgeSplit]\n" + report)
        return ({"a_path": a_dst, "b_path": b_dst, "report": report,
                 "src_fps": src_fps, "out_fps": int(seg.get("out_fps", 0) or 0),
                 "seg": seg_out, "total": total, "w": seg.get("w"), "h": seg.get("h"),
                 "n_guide": n_guide},
                total, report)


class TelaSaveVideo:
    """IMAGE(+AUDIO) → mp4，存进 output，节点上直接播。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "output_subfolder": ("STRING", {"default": "telabridge",
                                                "tooltip": "Subfolder under ComfyUI/output."}),
                "filename": ("STRING", {"default": "",
                                        "tooltip": "Empty = timestamped name. A value is still suffixed with the timestamp."}),
                "fps": ("INT", {"default": 0, "min": 0, "max": 120, "step": 1,
                                "tooltip": "0 = keep the native frame rate of the generated segment (Tela outputs 24fps). "
                                           "25/30/60 = resample while saving."}),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"
    OUTPUT_NODE = True

    def run(self, images, output_subfolder="telabridge", filename="", fps=0, audio=None):
        n = int(images.shape[0])
        H, W = int(images.shape[1]), int(images.shape[2])
        fps = float(fps or 24)
        fps = max(1.0, min(120.0, fps))
        sub = safe_subdir(output_subfolder, "telabridge")
        base = safe_name(filename, "")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = ("%s_%s" % (base, stamp)) if base else ("video_%s" % stamp)
        out_root = output_dir(sub, "telabridge")
        dst = os.path.join(out_root, name + ".mp4")

        tmp = tempfile.mkdtemp(prefix="_telasave_", dir=out_root)
        wav = None
        try:
            if audio is not None:
                wav = os.path.join(tmp, "a.wav")
                _write_wav(wav, audio["waveform"], audio["sample_rate"])

            cmd = [FFMPEG, "-y", "-v", "error",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
                   "-r", "%.6f" % fps, "-i", "-"]
            if wav:
                cmd += ["-i", wav]
            cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "medium",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            cmd += (["-c:a", "aac", "-b:a", "192k", "-ac", "2", "-shortest"] if wav else ["-an"])
            cmd += [dst]

            p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                for i in range(n):
                    arr = images[i].detach().cpu().numpy()
                    buf = (arr * 255.0).round().clip(0, 255).astype(np.uint8).tobytes()
                    p.stdin.write(buf)
                p.stdin.close()
            except BrokenPipeError:
                pass
            err = p.stderr.read().decode("utf-8", "replace")
            if p.wait() != 0:
                raise RuntimeError("Encoding failed:\n%s" % err[-1200:])
        finally:
            import shutil as _sh
            _sh.rmtree(tmp, ignore_errors=True)

        report = "%s  %d frames (%.2fs, %.0ffps) %dx%d%s" % (
            os.path.basename(dst), n, n / fps, fps, W, H, ", with audio" if wav else ", no audio")
        print("[TelaSaveVideo] " + report)
        ui = {"images": [{"filename": os.path.basename(dst), "subfolder": sub, "type": "output"}],
              "animated": (True,)}
        return {"ui": ui, "result": (dst, report)}


NODE_CLASS_MAPPINGS = {
    "TelaBridgeSplit": TelaBridgeSplit,
    "TelaSaveVideo": TelaSaveVideo,
    **_SEG,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaBridgeSplit": "TelaBridge Split (long video -> A/B by seconds)",
    "TelaSaveVideo": "TelaBridge Save Video",
    **_SEG_NAMES,
}
