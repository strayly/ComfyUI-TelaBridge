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

from .nodes import FFMPEG, FFPROBE, _run, probe_fps, probe_video, video_path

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
                "中间段有效时长秒": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 200.0, "step": 0.1,
                                        "tooltip": "中间段在成片里实际占几秒。填 0 = 时长由「长视频按秒切」的"
                                                   "结束点−起始点决定；填了正数就用这个时长，切点自动跟着走。"}),
                "首尾引导帧数": ("INT", {"default": 5, "min": 1, "max": 40, "step": 1,
                                   "tooltip": "每边钉几帧的默认值。1 = 走首尾帧锁，≥2 = 多帧钉"}),
                "成片帧率": ("INT", {"default": 0, "min": 0, "max": 120, "step": 1,
                                "tooltip": "0 = 跟源片帧率（源 30 就 30、源 24 就 24、源 10 就 10）。"
                                           "填了数才强制，填的和源不一致时 A/B 自动转成这个帧率。"}),
            },
            "optional": {
                "源视频": ("VIDEO", {"tooltip": "接上一段/前段素材，宽高自动从它读取，不用再选比例或百万像素。"
                                          "不接时兜底 544×960。"}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "TELASEG", "STRING")
    RETURN_NAMES = ("宽度", "高度", "中间段帧数", "段参数包", "说明")
    FUNCTION = "calc"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def calc(self, 中间段有效时长秒, 首尾引导帧数, 成片帧率=0, 源视频=None):
        w, h = 0, 0
        src_note = "兜底 544×960（没接源视频）"
        if 源视频 is not None:
            vp = video_path(源视频, "源视频")
            if vp and os.path.isfile(vp):
                _, pw, ph = probe_video(vp)
                if pw > 0 and ph > 0:
                    w, h = pw, ph
                    src_note = "源视频 %d×%d" % (pw, ph)
        if not w or not h:
            w, h = 544, 960
        w, h = _snap32(w), _snap32(h)

        n_guide = snap_guide(首尾引导帧数)
        sec_cfg = float(中间段有效时长秒 or 0)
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
        out_fps = int(成片帧率 or 0)
        fps_note = "跟源" if out_fps <= 0 else "%dfps" % out_fps
        sec_note = "时长 0 = 切点决定" if auto_sec else "时长 %.2f 秒" % sec
        note = ("%d×%d（%s）｜%s｜生成 %d 帧 = %.2f 秒｜头 %d + 新内容 %d（%.2f 秒）+ 尾 %d｜成片 %s"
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
                "桥接包": ("TELABRIDGE,H3BRIDGE", {"tooltip": "接双钉的桥接包输出，路径和帧数一包带走"}),
                "输出文件夹": ("STRING", {"default": "telabridge",
                                    "tooltip": "ComfyUI/output 下的子目录名，不要填绝对路径"}),
                "文件名": ("STRING", {"default": "",
                                  "tooltip": "留空 = 自动按时间戳命名；填了也会在后面加时间戳，不会覆盖旧成片"}),
                "保存中间段": ("BOOLEAN", {"default": True,
                                     "tooltip": "把生成段原片（含重复头尾）和掐帧后的内容各存一条 mp4"}),
                "生成分段演示": ("BOOLEAN", {"default": False,
                                      "tooltip": "关着就只出干净的成片。打开会另存一条 *_分段演示.mp4，"
                                                 "左上角标 A / MID / B 供对位，别当成品用"}),
                "前后段音频": (["沿用原片音频", "静音"], {"tooltip": "A、B 两段保留各自原片音轨；选「静音」则把这两段的声音去掉"}),
                "中间段音频": (["模型生成音频（对口型）", "静音", "沿用原片音频"],
                          {"tooltip": "新生成的中间段用哪条声音：\n"
                                     "· 模型生成音频（对口型）= 用采样器输出的 AUDIO，人声和中间段口型对齐（推荐）\n"
                                     "· 静音 = 中间段不要声音\n"
                                     "· 沿用原片音频 = 长视频模式从源片挖洞时间窗截音轨；两段模式取 A 尾+B 头拼接"
                                     "（背景音可用，人声不会和新口型对齐）"}),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("成片路径", "报告")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"
    OUTPUT_NODE = True

    def run(self, images, 桥接包, **kw):
        pkg = 桥接包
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
        sub = (kw.get("输出文件夹") or "telabridge").strip().strip("/\\") or "telabridge"
        base = (kw.get("文件名") or "").strip().strip("/\\")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = ("%s_%s" % (base, stamp)) if base else ("bridge_%s" % stamp)
        audio = kw.get("audio")
        ab_audio = kw.get("前后段音频", "沿用原片音频")
        mid_mode = kw.get("中间段音频", "模型生成音频（对口型）")
        keep_ab = ab_audio == "沿用原片音频"
        want_mid = bool(kw.get("保存中间段", True))
        want_demo = bool(kw.get("生成分段演示", False))

        total = images.shape[0]
        # 成片帧率：段参数里「成片帧率」>0 就用它，=0 就跟源视频（Split 探到的 src_fps）
        fps = float(pkg.get("fps") or 24.0)
        fps = max(1.0, min(120.0, fps))
        head = n_guide
        tail = 0 if extend else n_guide
        if total - head - tail < 1:
            raise RuntimeError("中间段只有 %d 帧，掐掉头尾各 %d 帧就空了。把中间段长度加大。"
                               % (total, n_guide))

        out_root = os.path.join(folder_paths.get_output_directory(), sub)
        os.makedirs(out_root, exist_ok=True)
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
            print("[TelaConcat] images=%d 帧  head=%d tail=%d 中间段留下 %d 帧（%.2f 秒，引擎 %gfps）成片 %g fps 画布 %d×%d"
                  % (total, head, tail, mid.shape[0], mid.shape[0] / ENGINE_FPS, ENGINE_FPS, fps, W, H), flush=True)

            model_wav = None
            if audio is not None:
                model_wav = os.path.join(tmp, "full.wav")
                _write_wav(model_wav, audio["waveform"], audio["sample_rate"])

            # 中间段声音来源：模型生成(对口型) / 静音 / 沿用原片
            mid_wav = None
            mid_skip = None
            if mid_mode == "模型生成音频（对口型）":
                mid_wav = model_wav
                mid_skip = head / ENGINE_FPS
            elif mid_mode == "沿用原片音频":
                orig = os.path.join(tmp, "orig_mid.wav")
                try:
                    mid_wav = _build_orig_middle_audio(pkg, mid.shape[0] / ENGINE_FPS, orig)
                except Exception as e:
                    print("[TelaConcat] 沿用原片音频失败，中间段静音：%s" % e)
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
                mid_raw_out = os.path.join(out_root, name + "_中间段原片.mp4")
                encode(dump(images, "raw"), mid_raw_out, total / ENGINE_FPS, interp=True)
                import shutil as _sh
                _sh.copyfile(mid_mp4, os.path.join(out_root, name + "_中间段掐帧.mp4"))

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
                demo = os.path.join(out_root, name + "_分段演示.mp4")
                _run([FFMPEG, "-y", "-v", "error", "-i", final, "-vf", vf,
                      "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                      "-c:a", "copy", "-movflags", "+faststart", demo])

            info = _run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                         "-count_frames", "-show_entries", "stream=nb_read_frames",
                         "-of", "csv=p=0", final]).decode().strip()
            others = " / ".join(x for x in (os.path.basename(mid_raw_out) if mid_raw_out else "",
                                            os.path.basename(demo) if demo else "") if x) or "无"
            fps_hint = ""
            audio_note = "音频：前后段=%s｜中间段=%s" % (
                "沿用原片" if keep_ab else "静音", mid_mode)
            if mid_mode == "模型生成音频（对口型）" and model_wav is None:
                audio_note += "（采样器未接 AUDIO，中间段静音）"
            if extend:
                report = ("成片 %s  %s 帧（%.2f 秒，%.0ffps）\n"
                          "A %d 帧 + 延长内容 %d 帧（%.2f 秒），尾部不锁\n"
                          "中间段生成 %d 帧，掐掉开头 %d 帧\n"
                          "%s\n其他文件：%s"
                          % (os.path.basename(final), info, int(info) / fps, fps,
                             a_keep, mid.shape[0], mid.shape[0] / ENGINE_FPS,
                             total, n_guide, audio_note, others) + fps_hint)
            else:
                report = ("成片 %s  %s 帧（%.2f 秒，%.0ffps）\n"
                          "A %d 帧 + 中间段新内容 %d 帧（%.2f 秒）+ B %d 帧\n"
                          "中间段生成 %d 帧，掐掉头尾各 %d 帧\n"
                          "%s\n其他文件：%s"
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
