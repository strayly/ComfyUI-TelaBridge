"""TelaBridge 整合节点：把原来散在「段参数 / 按秒切 / 双钉」三个节点里的参数收成两个节点。

节点 1 ``TelaBridgeLongSegment``：一条长视频，按开始/结束秒挖掉中间一段，
切成 A/B 后直接出帧钉、桥接包、首尾帧，下游只挂 latent / 参考集 / 拼接。

节点 2 ``TelaBridgeTwoClip``：前后两段现成视频（后段可空 = 延长），
前段按「倒数秒」、后段按「起始秒」定位钉帧窗口，其余参数同样集中在一个节点。

旧的 TelaSegSize / TelaBridgeSplit / TelaBridgePins 仍保留注册，兼容老工作流；
新 bundle 工作流一律走这两个整合节点。
"""
import os

import folder_paths

from .nodes import (probe_video, probe_fps, video_path, load_frames, to_tensor,
                    safe_subdir, safe_name, output_dir)
from .base_nodes import snap_len, snap_guide, _snap32
from .split_node import cut_frames, _has_audio

# Tela/H3 引擎内部时间线固定 24fps；源素材可能是 25/30/其他，A/B 的帧↔秒一律按各自源帧率算。
MODEL_FPS = 24.0


def _resolve(video_port, tag):
    """只认视频线（LoadVideo）；没接线返回空串，由调用方报错。"""
    if video_port is not None:
        return video_path(video_port, tag)
    return ""


def _seg_total(seg_sec, n_guide):
    total = snap_len(int(round(seg_sec * MODEL_FPS)) + 2 * n_guide)
    if total < 2 * n_guide + 1:
        total = snap_len(2 * n_guide + 18)
    return min(total, 3600)


def _build_pins(seg, a_path, b_path, a_drop_frames=0, b_drop_frames=0, src_fps=0.0):
    """A 尾 + B 头 → 帧号钉 / 首尾帧。返回 (pins, pkg, first, last, report)。

    a_drop_frames：从前段末尾舍弃的帧数（这些帧不进成片，也不参与钉帧）。
    b_drop_frames：从后段开头舍弃的帧数（同上）。
    """
    宽度 = int(seg["w"])
    高度 = int(seg["h"])
    total = int(seg["total"])
    if not a_path:
        raise RuntimeError("front clip is not connected.")

    a_fps = probe_fps(a_path)
    b_fps = probe_fps(b_path) if b_path else 0.0
    out_fps = int(seg.get("out_fps", 0) or 0)
    src_fps = float(src_fps or a_fps or 0)
    fps = float(out_fps) if out_fps > 0 else (src_fps if src_fps > 0 else 24.0)
    fps = max(1.0, min(120.0, fps))

    extend = not b_path
    want = snap_guide(int(seg.get("n_guide", 5) or 5))

    a_n, _, _ = probe_video(a_path)
    a_drop = max(0, min(int(a_drop_frames), max(0, a_n - 1)))
    a_keep = a_n - a_drop
    if extend:
        b_n = 0
        b_drop = 0
        b_keep = 0
        n = max(1, min(want, a_keep, total // 2))
    else:
        b_n, _, _ = probe_video(b_path)
        b_drop = max(0, min(int(b_drop_frames), max(0, b_n - 1)))
        b_keep = b_n - b_drop
        n = max(1, min(want, a_keep, b_keep, total // 2))
    if n < want:
        print("[TelaBridge] pins per side reduced from %d to %d (source or middle segment is shorter)" % (want, n))

    a_start = max(0, a_keep - n)
    a_img = to_tensor(load_frames(a_path, a_start, n), 宽度, 高度)

    if extend:
        if n == 1:
            pins = ()
            first_img, last_img = a_img[0:1], None
            mode = "extend, first frame locked (1 pin per side)"
        else:
            pins = tuple((i, a_img[i:i + 1]) for i in range(n))
            first_img, last_img = None, None
            mode = "extend, first %d frames pinned (tail free)" % n
        a_sec = a_keep / a_fps if a_fps > 0 else 0.0
        report = (
            "%s | source: %s\n"
            "A: %s, %d frames (%.2fs @%.2ffps), drop last %d frames, keep 0..%d; pin %d-%d (%d frames) -> frames 0..%d\n"
            "B: not connected, tail unpinned, the model continues on its own\n"
            "Middle: %d frames (%.2fs at engine %gfps), drop first %d frames -> +%.2fs, final %.2fs"
            % (mode, "two standalone clips" if not extend else "front clip only",
               os.path.basename(a_path), a_n, a_n / a_fps if a_fps > 0 else 0.0, a_fps,
               a_drop, a_keep - 1,
               a_start, a_start + n - 1, n, n - 1,
               total, total / MODEL_FPS, MODEL_FPS, n,
               (total - n) / MODEL_FPS, a_sec + (total - n) / MODEL_FPS)
        )
    else:
        b_start = b_drop
        b_img = to_tensor(load_frames(b_path, b_start, n), 宽度, 高度)
        if n == 1:
            pins = ()
            first_img, last_img = a_img[0:1], b_img[0:1]
            mode = "first/last frame lock (1 pin per side)"
        else:
            pins = tuple((i, a_img[i:i + 1]) for i in range(n))
            pins += tuple((total - n + j, b_img[j:j + 1]) for j in range(n))
            first_img, last_img = None, None
            mode = "frame pins (%d per side, %d total)" % (n, len(pins))
        a_sec = a_keep / a_fps if a_fps > 0 else 0.0
        b_sec = b_keep / b_fps if b_fps > 0 else 0.0
        report = (
            "%s | source: two standalone clips\n"
            "A: %s, %d frames (%.2fs @%.2ffps), drop last %d frames, keep 0..%d; pin %d-%d (%d frames) -> frames 0..%d\n"
            "B: %s, %d frames (%.2fs @%.2ffps), drop first %d frames, keep %d..%d; pin %d-%d (%d frames) -> frames %d..%d\n"
            "Middle: %d frames (%.2fs at engine %gfps), +%.2fs, total %.2fs"
            % (mode,
               os.path.basename(a_path), a_n, a_n / a_fps if a_fps > 0 else 0.0, a_fps,
               a_drop, a_keep - 1,
               a_start, a_start + n - 1, n, n - 1,
               os.path.basename(b_path), b_n, b_n / b_fps if b_fps > 0 else 0.0, b_fps,
               b_drop, b_start, b_n - 1,
               b_start, b_start + n - 1, n, total - n, total - 1,
               total, total / MODEL_FPS, MODEL_FPS,
               (total - 2 * n) / MODEL_FPS, a_sec + (total - 2 * n) / MODEL_FPS + b_sec)
        )

    pkg = {"a_path": a_path, "b_path": b_path, "a_n": a_n, "b_n": b_n,
           "a_drop": a_drop, "b_drop": b_drop, "a_keep": a_keep, "b_keep": b_keep,
           "n_guide": n, "b_start": b_drop, "a_total": a_n,
           "total": total, "mode": "extend" if extend else "bridge",
           "fps": fps, "src_fps": src_fps, "out_fps": out_fps,
           "a_fps": a_fps, "b_fps": b_fps, "report": report}
    return pins, pkg, first_img, last_img, report


class TelaBridgeLongSegment:
    """长视频：一条素材 → 按开始/结束秒挖洞 → 出 A/B 帧钉 + 桥接包。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "start_seconds": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 600.0, "step": 0.1,
                                            "tooltip": "Where the middle segment (the part to regenerate) starts, in seconds."}),
                "end_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.1,
                                          "tooltip": "Where it ends. With regen_seconds 0, hole length = end - start; "
                                                     "with a fixed duration leave 0 here (end = start + duration)."}),
                "regen_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 200.0, "step": 0.1,
                                            "tooltip": "How many seconds the middle segment takes. 0 = end - start; a positive value overrides it."}),
                "guide_frames": ("INT", {"default": 5, "min": 1, "max": 40, "step": 1,
                                         "tooltip": "Pins per side. 1 = first/last frame lock, 2+ = multi-frame pins."}),
                "output_fps": ("INT", {"default": 0, "min": 0, "max": 120, "step": 1,
                                       "tooltip": "0 = follow the source clip; set a number to force it (A/B are converted when they differ)."}),
            },
            "optional": {
                "video": ("VIDEO", {"tooltip": "The full clip from LoadVideo."}),
                "output_subfolder": ("STRING", {"default": "_split",
                                                "tooltip": "Subfolder under ComfyUI/output for the cut A/B clips."}),
                "dry_run": ("BOOLEAN", {"default": False,
                                        "tooltip": "Report cut points and frame numbers only; no files, no pins."}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "TELASEG", "TELASPLIT",
                     "MIE_TELA_REF2VA_FRAME_PINS", "TELABRIDGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("width", "height", "middle_frames", "segment", "split_pack",
                    "frame_pins", "bridge_pack", "first_frame", "last_frame", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def run(self, start_seconds=6.0, end_seconds=0.0, regen_seconds=0.0,
            guide_frames=5, output_fps=0, video=None, output_subfolder="_split", dry_run=False):
        src = _resolve(video, "video")
        if not src or not os.path.isfile(src):
            raise RuntimeError("video is empty - connect a clip from LoadVideo.")

        src_fps = probe_fps(src)
        n, sw, sh = probe_video(src)
        dur = n / src_fps if src_fps > 0 else 0.0

        out_fps_cfg = int(output_fps or 0)
        target_fps = float(out_fps_cfg) if out_fps_cfg > 0 else float(src_fps)
        target_fps = max(1.0, min(120.0, target_fps))
        if out_fps_cfg > 0 and abs(target_fps - src_fps) >= 0.05:
            fps_note = "source %.2ffps -> forced %g fps, A/B are converted while cutting\n" % (src_fps, target_fps, target_fps)
        else:
            fps_note = "source %.2ffps, A/B are cut without re-encoding\n" % src_fps

        t0 = max(0.0, float(start_seconds))
        t1_cfg = float(end_seconds or 0)
        sec_cfg = float(regen_seconds or 0)
        auto_sec = sec_cfg <= 0.0
        if auto_sec:
            if t1_cfg <= t0:
                raise RuntimeError("With regen_seconds 0 (cut-point mode), end_seconds must be larger than start_seconds.")
            seg_sec = t1_cfg - t0
            t1 = t1_cfg
            sec_source = "from cut points (%.2f -> %.2f)" % (t0, t1)
        else:
            seg_sec = sec_cfg
            t1 = t0 + seg_sec
            sec_source = "from regen_seconds %.2fs" % seg_sec
        if seg_sec <= 0:
            raise RuntimeError("Middle segment duration is 0: set regen_seconds, or move end_seconds past start_seconds.")

        n_guide = snap_guide(guide_frames)
        total = _seg_total(seg_sec, n_guide)
        w, h = _snap32(sw or 544), _snap32(sh or 960)

        if t0 * target_fps < 1:
            raise RuntimeError("start_seconds %.2f is too early: the front part needs at least 1 frame." % t0)
        if t1 >= dur:
            raise RuntimeError(
                "Cut point out of range: the clip has %d frames (%.2fs @%.2ffps), the middle segment starts at %.2fs "
                "and takes %.2fs, which leaves nothing for B. Move the start earlier, pull the end in, "
                "or shorten the duration."
                % (n, dur, src_fps, t0, seg_sec))

        seg = {"total": total, "n_guide": n_guide, "sec": seg_sec, "auto_sec": False,
               "w": w, "h": h, "out_fps": out_fps_cfg}

        a_frames = int(round(t0 * target_fps))
        b_frames = int(round((dur - t1) * target_fps))
        head = (
            "source: %s  %d frames (%.2fs, container %.2ffps) %dx%d\n"
            "front A : 0 - %.2fs (%d frames @%g)\n"
            "gap     : %.2f - %.2fs (%s, Tela generates %d frames = %.2fs) <- regenerated by Tela\n"
            "back  B : %.2f - %.2fs (%d frames @%g)\n"
            % (os.path.basename(src), n, dur, src_fps, sw, sh,
               t0, a_frames, target_fps,
               t0, t1, sec_source, total, seg_sec,
               t1, dur, b_frames, target_fps)
        )

        if dry_run:
            split_pkg = {"a_path": "", "b_path": "", "src_fps": src_fps, "out_fps": out_fps_cfg,
                         "seg": seg, "total": total, "w": w, "h": h, "n_guide": n_guide,
                         "src_path": src, "hole_t0": t0, "hole_t1": t1,
                         "src_has_audio": bool(_has_audio(src))}
            drill = head + fps_note + "(dry run: nothing written, no pins built)"
            return (w, h, total, seg, split_pkg, (), {}, None, None, drill)

        import time
        sub = safe_subdir(output_subfolder, "_split")
        out_root = output_dir(sub, "_split")
        base = safe_name(os.path.splitext(os.path.basename(src))[0], "video")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        a_dst = os.path.join(out_root, "%s_A_%s.mp4" % (base, stamp))
        b_dst = os.path.join(out_root, "%s_B_%s.mp4" % (base, stamp))
        audio = _has_audio(src)
        cut_frames(src, a_dst, 0.0, t0, audio, target_fps)
        cut_frames(src, b_dst, t1, dur, audio, target_fps)

        pins, pkg, first_img, last_img, pins_report = _build_pins(
            seg, a_dst, b_dst, src_fps=src_fps)
        # 源片挖洞信息留给拼接节点：中间段「沿用原片音频」时从源片对应时间窗截音轨
        pkg["src_path"] = src
        pkg["hole_t0"] = t0
        pkg["hole_t1"] = t1
        pkg["src_has_audio"] = bool(audio)
        split_pkg = {"a_path": a_dst, "b_path": b_dst, "src_fps": src_fps,
                     "out_fps": out_fps_cfg, "seg": seg, "total": total,
                     "w": w, "h": h, "n_guide": n_guide,
                     "src_path": src, "hole_t0": t0, "hole_t1": t1,
                     "src_has_audio": bool(audio)}
        report = head + fps_note + "A -> %s\nB -> %s\naudio: %s\n\n%s" % (
            os.path.basename(a_dst), os.path.basename(b_dst),
            "kept" if audio else "source has no audio track", pins_report)
        print("[TelaBridgeLongSegment]\n" + report)
        return (w, h, total, seg, split_pkg, pins, pkg, first_img, last_img, report)


class TelaBridgeTwoClip:
    """前后两段现成视频：前段倒数秒 / 后段起始秒定位钉帧窗口，后段可空 = 延长。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "regen_seconds": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 200.0, "step": 0.1,
                                            "tooltip": "How many seconds the middle segment takes (must be positive in two-clip mode)."}),
                "guide_frames": ("INT", {"default": 5, "min": 1, "max": 40, "step": 1,
                                         "tooltip": "Pins per side. 1 = first/last frame lock, 2+ = multi-frame pins."}),
                "output_fps": ("INT", {"default": 0, "min": 0, "max": 120, "step": 1,
                                       "tooltip": "0 = follow the front clip; set a number to force it."}),
            },
            "optional": {
                "front_video": ("VIDEO", {"tooltip": "Front clip from LoadVideo."}),
                "back_video": ("VIDEO", {"tooltip": "Back clip from LoadVideo. Leave empty to extend the front clip forward."}),
                "front_trim_seconds": ("FLOAT", {"default": 0.0, "min": -300.0, "max": 300.0, "step": 0.1,
                                                 "tooltip": "Drop this many seconds from the end of the front clip (0 = keep all). "
                                                            "Sign is ignored: front clip 20s + 2 keeps 18s and continues from its last frame."}),
                "back_skip_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 300.0, "step": 0.1,
                                                "tooltip": "Drop this many seconds from the start of the back clip (0 = keep all). "
                                                           "2 = skip the first 2s and pin from there."}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "TELASEG",
                     "MIE_TELA_REF2VA_FRAME_PINS", "TELABRIDGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("width", "height", "middle_frames", "segment",
                    "frame_pins", "bridge_pack", "first_frame", "last_frame", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def run(self, regen_seconds=4.0, guide_frames=5, output_fps=0,
            front_video=None, back_video=None,
            front_trim_seconds=0.0, back_skip_seconds=0.0):
        a_path = _resolve(front_video, "front_video")
        if not a_path or not os.path.isfile(a_path):
            raise RuntimeError("front_video is empty - connect a clip from LoadVideo.")

        b_path = _resolve(back_video, "back_video")
        if b_path and not os.path.isfile(b_path):
            raise RuntimeError("back clip does not exist: %s" % b_path)

        a_n, sw, sh = probe_video(a_path)
        a_fps = probe_fps(a_path)
        w, h = _snap32(sw or 544), _snap32(sh or 960)

        seg_sec = float(regen_seconds)
        if seg_sec <= 0:
            raise RuntimeError("regen_seconds must be positive in two-clip mode.")
        n_guide = snap_guide(guide_frames)
        total = _seg_total(seg_sec, n_guide)
        out_fps_cfg = int(output_fps or 0)

        seg = {"total": total, "n_guide": n_guide, "sec": seg_sec, "auto_sec": False,
               "w": w, "h": h, "out_fps": out_fps_cfg}

        a_drop_sec = abs(float(front_trim_seconds))
        b_drop_sec = max(0.0, float(back_skip_seconds))
        a_drop_frames = int(round(a_drop_sec * a_fps))
        b_fps = probe_fps(b_path) if b_path else 0.0
        b_drop_frames = int(round(b_drop_sec * b_fps)) if b_path else 0

        pins, pkg, first_img, last_img, report = _build_pins(
            seg, a_path, b_path, a_drop_frames=a_drop_frames, b_drop_frames=b_drop_frames,
            src_fps=a_fps)
        head = "%dx%d | %.2fs | %d frames | output %s\n" % (
            w, h, seg_sec, total, "follow source" if out_fps_cfg <= 0 else "%dfps" % out_fps_cfg)
        print("[TelaBridgeTwoClip]\n" + head + report)
        return (w, h, total, seg, pins, pkg, first_img, last_img, head + report)


NODE_CLASS_MAPPINGS = {
    "TelaBridgeLongSegment": TelaBridgeLongSegment,
    "TelaBridgeTwoClip": TelaBridgeTwoClip,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaBridgeLongSegment": "TelaBridge Long Segment (start/end sec -> pins + pack)",
    "TelaBridgeTwoClip": "TelaBridge Two Clip (front tail / back start -> pins + pack)",
}
