"""TelaBridge 自带的段参数 / 拼接节点（原 H3Bridge 那两个的内部实现，搬进来做到单包自足）。

为什么要搬：TelaBridge 发布给别人用时，不能再要求先装 ComfyUI-H3Bridge。
对外仍是 TelaSegSize / TelaConcat 两个独立节点，类型名 TELASEG / TELABRIDGE。

帧数吸附保留 17k+5（原 H3 的约束），Tela 的 Frame Pins 本身不限帧数，
但空 latent 的 length 也走这里，两边一致才不会对不上。
"""
import os
import subprocess
import tempfile
import time
import wave

import numpy as np

import folder_paths

from .nodes import (FFMPEG, FFPROBE, _run, probe_fps, probe_video, video_path,
                    safe_subdir, safe_name, output_dir)

def _snap32(v):
    """宽高吸附到 32 的倍数（H3 latent 按 16/32 切块）。"""
    return max(32, int(round(float(v) / 32.0)) * 32)


# Tela/H3 引擎内部时间线固定 24fps；源素材帧率以各自容器实测为准。
ENGINE_FPS = 24.0


def snap_guide(n):
    """钉帧数吸附：1 就是单帧钉，否则取 17k+5（1 / 5 / 22 / 39 …）。"""
    n = int(n)
    if n <= 1:
        return 1
    if n < 5:
        return 5
    while n % 17 != 5:
        n -= 1
    return n


def snap_len(frames):
    """总帧数吸附到最近的 17k+5（就近取整，不往下砍）。"""
    n = max(5, int(round(float(frames))))
    k = int(round((n - 5) / 17.0))
    return max(5, 17 * max(0, k) + 5)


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


def _has_audio(path):
    if not path or not os.path.isfile(path):
        return False
    out = _run([FFPROBE, "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=index", "-of", "csv=p=0", path]).decode().strip()
    return bool(out)


def _audio_duration(path):
    try:
        out = _run([FFPROBE, "-v", "error", "-select_streams", "a:0",
                    "-show_entries", "stream=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1", path]).decode().strip()
        return float(out)
    except Exception:
        return 0.0


def _build_orig_middle_audio(pkg, mid_sec, dst_wav):
    """按桥接包为中间段拼一条「沿用原片」音轨；无源音轨时返回 None。

    长视频挖洞：从源片 [hole_t0, hole_t1) 时间窗截音轨。
    两段衔接：A 保留段的尾 1 秒 + B 保留段的头 1 秒淡入淡出拼接，补/裁到中间段时长
    （前段末尾、后段开头被舍弃的部分不参与取音）。
    单段延长：A 保留段的尾 1 秒循环铺满中间段。
    """
    a_path = pkg.get("a_path") or ""
    b_path = pkg.get("b_path") or ""
    extend = pkg.get("mode") == "extend" or not b_path
    mid_sec = max(0.1, float(mid_sec))

    if pkg.get("src_path") and pkg.get("hole_t0") is not None:
        src = pkg["src_path"]
        if not _has_audio(src):
            return None
        t0 = float(pkg.get("hole_t0") or 0.0)
        t1 = float(pkg.get("hole_t1") or t0 + mid_sec)
        af = ("atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS,"
              "apad=whole_dur=%.6f" % (t0, t1, mid_sec))
        _run([FFMPEG, "-y", "-v", "error", "-i", src, "-vn", "-ac", "2", "-ar", "48000",
              "-af", af, dst_wav])
        return dst_wav

    if not _has_audio(a_path):
        return None
    a_dur = _audio_duration(a_path)
    a_fps = float(pkg.get("a_fps") or 0) or 0.0
    a_keep = int(pkg.get("a_keep") or 0)
    a_keep_sec = (a_keep / a_fps) if a_fps > 0 else a_dur
    a_keep_sec = min(a_keep_sec, a_dur)
    tail = min(1.0, a_keep_sec)
    if extend:
        tail_start = max(0.0, a_keep_sec - tail)
        _run([FFMPEG, "-y", "-v", "error", "-i", a_path, "-vn", "-ac", "2", "-ar", "48000",
              "-af", "atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS,"
                     "aloop=loop=-1:size=2147483647,apad=whole_dur=%.6f,atrim=0:%.6f"
                     % (tail_start, a_keep_sec, mid_sec, mid_sec),
              dst_wav])
        return dst_wav

    if not _has_audio(b_path):
        return None
    b_dur = _audio_duration(b_path)
    b_fps = float(pkg.get("b_fps") or 0) or 0.0
    b_drop = int(pkg.get("b_drop") or 0)
    b_head0 = (b_drop / b_fps) if b_fps > 0 else 0.0
    head = min(1.0, max(0.0, b_dur - b_head0))
    af = ("[0:a]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS[at];"
          "[1:a]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS[bh];"
          "[at][bh]acrossfade=d=0.25:c1=tri:c2=tri,apad=whole_dur=%.6f,atrim=0:%.6f[aout]"
          % (max(0.0, a_keep_sec - tail), a_keep_sec, b_head0, b_head0 + head, mid_sec, mid_sec))
    _run([FFMPEG, "-y", "-v", "error", "-i", a_path, "-i", b_path,
          "-vn", "-ac", "2", "-ar", "48000", "-filter_complex", af,
          "-map", "[aout]", dst_wav])
    return dst_wav


class TelaSegSize:
    """段参数：时长秒 + 引导帧数 → 宽 / 高 / 中间段总帧数 / 段参数包。

    宽高不再手填：接了「源视频」就自动读它的宽高；没接才兜底 544×960。
    单独成节点是为了避开「宽高又回给段参数」的环，也省得同一份数字填两遍。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segment_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 200.0, "step": 0.1,
                                              "tooltip": "How many seconds the middle segment takes in the final video. "
                                                         "0 = decided by end_seconds - start_seconds in TelaBridge Split."}),
                "guide_frames": ("INT", {"default": 5, "min": 1, "max": 40, "step": 1,
                                         "tooltip": "Pins per side. 1 = first/last frame lock, 2+ = multi-frame pins."}),
                "output_fps": ("INT", {"default": 0, "min": 0, "max": 120, "step": 1,
                                       "tooltip": "0 = follow the source clip (30 stays 30, 24 stays 24). "
                                                  "Set a number to force it; A/B are converted when they differ."}),
            },
            "optional": {
                "source_video": ("VIDEO", {"tooltip": "Connect the front clip; width/height are read from it automatically. "
                                                      "Falls back to 544x960 when empty."}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "TELASEG", "STRING")
    RETURN_NAMES = ("width", "height", "middle_frames", "segment", "note")
    FUNCTION = "calc"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def calc(self, segment_seconds, guide_frames, output_fps=0, source_video=None):
        w, h = 0, 0
        src_note = "fallback 544x960 (no source video)"
        if source_video is not None:
            vp = video_path(source_video, "source_video")
            if vp and os.path.isfile(vp):
                _, pw, ph = probe_video(vp)
                if pw > 0 and ph > 0:
                    w, h = pw, ph
                    src_note = "source video %dx%d" % (pw, ph)
        if not w or not h:
            w, h = 544, 960
        w, h = _snap32(w), _snap32(h)

        n_guide = snap_guide(guide_frames)
        sec_cfg = float(segment_seconds or 0)
        auto_sec = sec_cfg <= 0.0
        if auto_sec:
            # 时长 0 = 切点模式：真正时长由「长视频按秒切」的起止点决定，这里先给个占位帧数
            sec = 0.0
            total = snap_len(2 * n_guide + 18)
        else:
            sec = sec_cfg
            total = snap_len(int(round(sec * ENGINE_FPS)) + 2 * n_guide)
            if total < 2 * n_guide + 1:
                total = snap_len(2 * n_guide + 18)
        total = min(total, 3600)
        out_fps = int(output_fps or 0)
        fps_note = "follow source" if out_fps <= 0 else "%dfps" % out_fps
        sec_note = "seconds decided by cut points" if auto_sec else "%.2fs" % sec
        note = ("%dx%d (%s) | %s | generate %d frames = %.2fs | head %d + new %d (%.2fs) + tail %d | output %s"
                % (w, h, src_note, sec_note, total, total / ENGINE_FPS, n_guide,
                   total - 2 * n_guide, (total - 2 * n_guide) / ENGINE_FPS, n_guide, fps_note))
        seg = {"total": total, "n_guide": n_guide, "sec": sec, "auto_sec": auto_sec,
               "w": w, "h": h, "out_fps": out_fps}
        return (w, h, total, seg, note)


class TelaConcat:
    """中间段掐掉头尾重复帧 → 与 A、B 拼成成片 → 节点上直接播。

    没有 B（延长模式）时只掐开头 n 帧，剩下整段接在 A 后面。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "bridge_pack": ("TELABRIDGE,H3BRIDGE", {"tooltip": "bridge_pack output of the pins node; carries paths and frame counts."}),
                "output_subfolder": ("STRING", {"default": "telabridge",
                                                "tooltip": "Subfolder under ComfyUI/output. Absolute paths are ignored."}),
                "filename": ("STRING", {"default": "",
                                        "tooltip": "Empty = timestamped name. A value is still suffixed with the timestamp, so old renders are never overwritten."}),
                "save_middle": ("BOOLEAN", {"default": True,
                                            "tooltip": "Also save the raw generated middle segment and the trimmed version."}),
                "make_demo": ("BOOLEAN", {"default": False,
                                          "tooltip": "Off = clean final video only. On = extra *_demo.mp4 with A / MID / B labels in the corner, for alignment checks."}),
                "ab_audio": (["keep_source_audio", "silent"], {"tooltip": "A and B keep their own audio track. silent mutes both."}),
                "middle_audio": (["model_audio", "silent", "keep_source_audio"],
                                 {"tooltip": "Audio for the newly generated middle segment:\n"
                                             "· model_audio = use the AUDIO output of the sampler, lip-synced to the new segment (recommended)\n"
                                             "· silent = no audio for the middle segment\n"
                                             "· keep_source_audio = long-video mode takes the audio of the hole window from the source clip; "
                                             "two-clip mode splices A tail + B head (background sound works, speech will not match the new lip movement)"}),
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

    def run(self, images, bridge_pack, **kw):
        pkg = bridge_pack
        a_path = pkg["a_path"]
        b_path = pkg.get("b_path") or ""
        a_n = pkg["a_n"]
        b_n = int(pkg.get("b_n") or 0)
        n_guide = pkg["n_guide"]
        extend = pkg.get("mode") == "extend" or not b_path
        a_drop = int(pkg.get("a_drop") or 0)
        b_drop = int(pkg.get("b_drop") or 0)
        a_keep = int(pkg.get("a_keep") or a_n)
        b_keep = int(pkg.get("b_keep") or b_n)
        a_fps = float(pkg.get("a_fps") or 0) or probe_fps(a_path) or 24.0
        b_fps = float(pkg.get("b_fps") or 0) or (probe_fps(b_path) if b_path else 24.0)
        a_keep = max(0, min(a_keep, a_n))
        b_keep = max(0, min(b_keep, b_n))
        if extend:
            b_n = 0
        sub = safe_subdir(kw.get("output_subfolder"), "telabridge")
        base = safe_name(kw.get("filename"), "")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = ("%s_%s" % (base, stamp)) if base else ("bridge_%s" % stamp)
        audio = kw.get("audio")
        ab_audio = kw.get("ab_audio", "keep_source_audio")
        mid_mode = kw.get("middle_audio", "model_audio")
        keep_ab = ab_audio == "keep_source_audio"
        want_mid = bool(kw.get("save_middle", True))
        want_demo = bool(kw.get("make_demo", False))

        total = images.shape[0]
        # 成片帧率：段参数里「成片帧率」>0 就用它，=0 就跟源视频（Split 探到的 src_fps）
        fps = float(pkg.get("fps") or 24.0)
        fps = max(1.0, min(120.0, fps))
        head = n_guide
        tail = 0 if extend else n_guide
        if total - head - tail < 1:
            raise RuntimeError("middle segment has only %d frames, trimming %d from each side empties it. Make the middle segment longer."
                               % (total, n_guide))

        out_root = output_dir(sub, "telabridge")
        tmp = tempfile.mkdtemp(prefix="_telabridge_", dir=out_root)

        from PIL import Image as PILImage

        def dump(seq, folder):
            d = os.path.join(tmp, folder)
            os.makedirs(d, exist_ok=True)
            for i in range(seq.shape[0]):
                arr = (seq[i].detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                PILImage.fromarray(arr).save(os.path.join(d, "%05d.png" % i))
            return os.path.join(d, "%05d.png")

        try:
            H0, W0 = int(images.shape[1]), int(images.shape[2])
            # 成片画布以 A 段（第一段素材）的原生宽高为准；探不到才退回中间段生成尺寸。
            try:
                _, aw, ah = probe_video(a_path)
            except Exception:
                aw, ah = 0, 0
            W, H = (aw, ah) if aw > 0 and ah > 0 else (W0, H0)
            mid = images[head:total - tail]
            print("[TelaConcat] images=%d frames  head=%d tail=%d  middle keeps %d frames (%.2fs at engine %gfps)  output %g fps  canvas %dx%d"
                  % (total, head, tail, mid.shape[0], mid.shape[0] / ENGINE_FPS, ENGINE_FPS, fps, W, H), flush=True)

            model_wav = None
            if audio is not None:
                model_wav = os.path.join(tmp, "full.wav")
                _write_wav(model_wav, audio["waveform"], audio["sample_rate"])

            # 中间段声音来源：模型生成(对口型) / 静音 / 沿用原片
            mid_wav = None
            mid_skip = None
            if mid_mode == "model_audio":
                mid_wav = model_wav
                mid_skip = head / ENGINE_FPS
            elif mid_mode == "keep_source_audio":
                orig = os.path.join(tmp, "orig_mid.wav")
                try:
                    mid_wav = _build_orig_middle_audio(pkg, mid.shape[0] / ENGINE_FPS, orig)
                except Exception as e:
                    print("[TelaConcat] keep_source_audio failed, middle segment muted: %s" % e)
                    mid_wav = None

            def encode(pattern, dst, keep_sec, wav=None, skip_sec=None, interp=False, canvas=False):
                cmd = [FFMPEG, "-y", "-v", "error", "-framerate", str(int(ENGINE_FPS)), "-i", pattern]
                if wav:
                    if skip_sec is not None:
                        cmd += ["-ss", "%.5f" % skip_sec, "-t", "%.5f" % keep_sec, "-i", wav]
                    else:
                        cmd += ["-t", "%.5f" % keep_sec, "-i", wav]
                else:
                    # 静音也铺一条立体声音轨，保持三段流结构一致，避免 concat 流不一致
                    cmd += ["-f", "lavfi", "-i",
                            "anullsrc=channel_layout=stereo:sample_rate=48000"]
                if canvas:
                    vf = ("scale=%d:%d:force_original_aspect_ratio=decrease,"
                          "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p" % (W, H, W, H))
                else:
                    vf = "scale=%d:%d,setsar=1,format=yuv420p" % (W0, H0)
                if interp and fps > ENGINE_FPS + 0.05:
                    # 引擎 24 → 高帧率：用运动插值补帧，别用 -r（那是重复帧，每 4~5 帧顿一下）
                    vf += (",minterpolate=fps=%.6f:mi_mode=mci:mc_mode=aobmc"
                           ":me_mode=bidir:vsbmc=1" % fps)
                cmd += ["-vf", vf, "-r", "%.6f" % fps, "-fps_mode", "cfr"]
                if wav:
                    # 音频比画面短时补静音，别用 -shortest：那样音频短一截就会把画面也砍掉
                    # 统一重采样到 48kHz 立体声：三段采样率混装（源片可能 32k/44.1k，静音轨 48k）
                    # 进 concat 会让后段音轨错位，必须在分段阶段就拉齐。
                    cmd += ["-af", "aresample=48000,aformat=channel_layouts=stereo,apad",
                            "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-ac", "2"]
                else:
                    cmd += ["-c:a", "aac", "-b:a", "128k", "-ac", "2", "-shortest"]
                cmd += ["-t", "%.5f" % keep_sec]
                cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "medium", dst]
                _run(cmd)

            mid_mp4 = os.path.join(tmp, "mid.mp4")
            encode(dump(mid, "mid"), mid_mp4, mid.shape[0] / ENGINE_FPS,
                   wav=mid_wav, skip_sec=mid_skip, interp=True, canvas=True)

            def norm(src, dst, keep_audio, start_sec=0.0, end_sec=None):
                sfps = probe_fps(src)
                vf = ("scale=%d:%d:force_original_aspect_ratio=decrease,"
                      "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p" % (W, H, W, H))
                if fps > sfps + 0.05:
                    # A/B 是原生的低帧率，目标更高时补帧，别用 -r（重复帧会顿）
                    vf += (",minterpolate=fps=%.6f:mi_mode=mci:mc_mode=aobmc"
                           ":me_mode=bidir:vsbmc=1" % fps)
                use_src_audio = bool(keep_audio and _has_audio(src))
                # 这一段的实际长度：apad 是无限补静音，必须显式给 -t 收口，
                # 否则画面走完 ffmpeg 还在编码，节点直接卡死。
                n_src, _, _ = probe_video(src)
                _start = start_sec or 0.0
                seg_dur = max(0.04, (n_src / sfps if sfps > 0 else 0.0) - _start)
                if end_sec is not None:
                    seg_dur = max(0.04, min(seg_dur, end_sec - _start))
                cmd = [FFMPEG, "-y", "-v", "error", "-i", src]
                if start_sec and start_sec > 0:
                    cmd += ["-ss", "%.5f" % start_sec]
                if end_sec is not None:
                    cmd += ["-t", "%.5f" % max(0.0, end_sec - start_sec)]
                if not use_src_audio:
                    cmd += ["-f", "lavfi", "-i",
                            "anullsrc=channel_layout=stereo:sample_rate=48000"]
                cmd += ["-vf", vf,
                        "-r", "%.6f" % fps, "-fps_mode", "cfr",
                        "-c:v", "libx264", "-crf", "16"]
                if use_src_audio:
                    # 沿用原片音轨：统一重采样到 48kHz 立体声并补静音，和静音轨/中间段采样率对齐；
                    # -t 把 apad 的无限静音截到本段长度，别让节点卡在那儿一直编码。
                    cmd += ["-af", "aresample=48000,aformat=channel_layouts=stereo,apad",
                            "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                            "-t", "%.5f" % seg_dur]
                else:
                    cmd += ["-c:a", "aac", "-b:a", "128k", "-ac", "2", "-shortest"]
                cmd += [dst]
                _run(cmd)

            a_keep_sec = a_keep / a_fps if a_fps > 0 else None
            a_mp4 = os.path.join(tmp, "a.mp4")
            norm(a_path, a_mp4, keep_ab, start_sec=0.0, end_sec=a_keep_sec)
            parts = [a_mp4, mid_mp4]
            if not extend:
                b_mp4 = os.path.join(tmp, "b.mp4")
                b_head_sec = b_drop / b_fps if b_fps > 0 else 0.0
                b_end_sec = b_n / b_fps if b_fps > 0 else None
                norm(b_path, b_mp4, keep_ab, start_sec=b_head_sec, end_sec=b_end_sec)
                parts.append(b_mp4)

            lst = os.path.join(tmp, "list.txt")
            with open(lst, "w", encoding="utf-8") as f:
                for p in parts:
                    f.write("file '%s'\n" % p.replace("'", "'\\''"))

            final = os.path.join(out_root, name + ".mp4")
            # 最后一条也重编码，把三段的时间戳彻底拉齐（copy 拼接偶发段间空隙，播放会顿）
            _run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
                  "-vf", "setsar=1,format=yuv420p", "-r", "%.6f" % fps, "-fps_mode", "cfr",
                  "-af", "aresample=48000,aformat=channel_layouts=stereo", "-ar", "48000",
                  "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                  "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                  "-movflags", "+faststart", final])

            mid_raw_out = ""
            if want_mid:
                mid_raw_out = os.path.join(out_root, name + "_middle_raw.mp4")
                encode(dump(images, "raw"), mid_raw_out, total / ENGINE_FPS, interp=True)
                import shutil as _sh
                _sh.copyfile(mid_mp4, os.path.join(out_root, name + "_middle_trimmed.mp4"))

            demo = ""
            if want_demo:
                a_sec = a_keep / a_fps if a_fps > 0 else 0.0
                mid_sec = mid.shape[0] / ENGINE_FPS
                b_sec = b_keep / b_fps if b_fps > 0 and b_n else 0.0
                # 标注按帧号画，成片帧率不是 24 时用秒换算
                span24 = [(0.0, a_sec, "A"), (a_sec, a_sec + mid_sec, "MID")]
                if not extend:
                    span24.append((a_sec + mid_sec, a_sec + mid_sec + b_sec, "B"))
                spans = [(int(round(s0 * fps)), max(int(round(s1 * fps)) - 1, int(round(s0 * fps)) + 1), lb)
                         for s0, s1, lb in span24]
                font = "C\\:/Windows/Fonts/arialbd.ttf"
                if not os.path.isfile("C:/Windows/Fonts/arialbd.ttf"):
                    font = "C\\:/Windows/Fonts/arial.ttf"
                vf = ",".join(
                    "drawtext=fontfile='%s':text='%s':x=28:y=28:fontsize=46:fontcolor=yellow"
                    ":box=1:boxcolor=black@0.55:boxborderw=12:enable='between(n\\,%d\\,%d)'"
                    % (font, lb, n0, n1) for n0, n1, lb in spans)
                demo = os.path.join(out_root, name + "_demo.mp4")
                _run([FFMPEG, "-y", "-v", "error", "-i", final, "-vf", vf,
                      "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                      "-c:a", "copy", "-movflags", "+faststart", demo])

            info = _run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                         "-count_frames", "-show_entries", "stream=nb_read_frames",
                         "-of", "csv=p=0", final]).decode().strip()
            others = " / ".join(x for x in (os.path.basename(mid_raw_out) if mid_raw_out else "",
                                            os.path.basename(demo) if demo else "") if x) or "none"
            fps_hint = ""
            audio_note = "audio: A/B=%s | middle=%s" % (
                "keep_source_audio" if keep_ab else "silent", mid_mode)
            if mid_mode == "model_audio" and model_wav is None:
                audio_note += " (no AUDIO on the sampler input, middle segment muted)"
            if extend:
                report = ("final %s  %s frames (%.2fs, %.0ffps)\n"
                          "A %d frames + extension %d frames (%.2fs), tail unpinned\n"
                          "middle generated %d frames, dropped first %d frames\n"
                          "%s\nother files: %s"
                          % (os.path.basename(final), info, int(info) / fps, fps,
                             a_keep, mid.shape[0], mid.shape[0] / ENGINE_FPS,
                             total, n_guide, audio_note, others) + fps_hint)
            else:
                report = ("final %s  %s frames (%.2fs, %.0ffps)\n"
                          "A %d frames + middle %d frames (%.2fs) + B %d frames\n"
                          "middle generated %d frames, dropped %d from each side\n"
                          "%s\nother files: %s"
                          % (os.path.basename(final), info, int(info) / fps, fps,
                             a_keep, mid.shape[0], mid.shape[0] / ENGINE_FPS, b_keep,
                             total, n_guide, audio_note, others) + fps_hint)
            ui = {"images": [{"filename": os.path.basename(final),
                              "subfolder": sub, "type": "output"}],
                  "animated": (True,)}
            return {"ui": ui, "result": (final, report)}
        finally:
            import shutil as _sh
            _sh.rmtree(tmp, ignore_errors=True)
