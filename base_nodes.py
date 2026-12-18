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

from .nodes import FFMPEG, FFPROBE, _run, probe_fps

RATIOS = {
    "9:16 竖屏": (9, 16),
    "16:9 横屏": (16, 9),
    "3:4 竖屏": (3, 4),
    "4:3 横屏": (4, 3),
    "1:1 方形": (1, 1),
}


def calc_size(ratio_key, megapixels):
    """横竖屏 + 百万像素 → 宽高（吸附到 16 的倍数，latent 按 16 切块）。"""
    rw, rh = RATIOS.get(ratio_key, (9, 16))
    px = max(0.05, float(megapixels)) * 1e6
    w = (px * rw / rh) ** 0.5
    h = (px * rh / rw) ** 0.5
    w = max(16, int(round(w / 16.0)) * 16)
    h = max(16, int(round(h / 16.0)) * 16)
    return w, h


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


class TelaSegSize:
    """横竖屏 + 百万像素 + 秒数 → 宽 / 高 / 中间段总帧数 / 段参数包。

    单独成节点是为了避开「宽高又回给段参数」的环，也省得同一份数字填两遍。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "横竖屏": (list(RATIOS.keys()), {"default": "9:16 竖屏"}),
                "百万像素": ("FLOAT", {"default": 0.52, "min": 0.05, "max": 2.0, "step": 0.01,
                                  "tooltip": "0.52 ≈ 544×960 竖屏；1.0 ≈ 768×1360 竖屏"}),
                "中间段有效时长秒": ("FLOAT", {"default": 4.0, "min": 0.2, "max": 200.0, "step": 0.1,
                                        "tooltip": "中间段成片里实际占几秒。生成帧数 = 秒×24 + 头尾各 n 帧"}),
                "首尾引导帧数": ("INT", {"default": 5, "min": 1, "max": 40, "step": 1,
                                   "tooltip": "每边钉几帧的默认值。1 = 走首尾帧锁，≥2 = 多帧钉"}),
                "成片帧率": ("INT", {"default": 30, "min": 0, "max": 120, "step": 1,
                                  "tooltip": "默认 30。60Hz 屏幕上 30fps 正好 2:2 刷新，24fps 是 2.5:1 会看着一顿一顿。"
                                             "0 = 跟源的真实帧率；填 24/25/30/48/60 = 强制。"
                                             "生成段内部永远是 24fps，这里只管最后那条成片，升帧走运动插值。"}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "TELASEG", "STRING")
    RETURN_NAMES = ("宽度", "高度", "中间段帧数", "段参数包", "说明")
    FUNCTION = "calc"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def calc(self, 横竖屏, 百万像素, 中间段有效时长秒, 首尾引导帧数, 成片帧率=0):
        w, h = calc_size(横竖屏, 百万像素)
        n_guide = snap_guide(首尾引导帧数)
        sec = max(0.2, float(中间段有效时长秒))
        total = snap_len(int(round(sec * 24)) + 2 * n_guide)
        if total < 2 * n_guide + 1:
            total = snap_len(2 * n_guide + 18)
        total = min(total, 3600)
        out_fps = int(成片帧率 or 0)
        fps_note = "跟源" if out_fps <= 0 else "%dfps" % out_fps
        note = ("%d×%d（%.2f 百万像素）｜生成 %d 帧 = %.2f 秒｜头 %d + 新内容 %d（%.2f 秒）+ 尾 %d｜成片 %s"
                % (w, h, (w * h) / 1e6, total, total / 24.0, n_guide,
                   total - 2 * n_guide, (total - 2 * n_guide) / 24.0, n_guide, fps_note))
        seg = {"total": total, "n_guide": n_guide, "sec": sec, "w": w, "h": h, "out_fps": out_fps}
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
                "生成分段演示": ("BOOLEAN", {"default": True,
                                      "tooltip": "在成片左上角标出 A / MID / B，看接缝位置"}),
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
        if extend:
            b_n = 0
        sub = (kw.get("输出文件夹") or "telabridge").strip().strip("/\\") or "telabridge"
        base = (kw.get("文件名") or "").strip().strip("/\\")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = ("%s_%s" % (base, stamp)) if base else ("bridge_%s" % stamp)
        audio = kw.get("audio")
        want_mid = bool(kw.get("保存中间段", True))
        want_demo = bool(kw.get("生成分段演示", True))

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
            H, W = int(images.shape[1]), int(images.shape[2])
            mid = images[head:total - tail]
            print("[TelaConcat] images=%d 帧  head=%d tail=%d 中间段留下 %d 帧（%.2f 秒）成片 %g fps"
                  % (total, head, tail, mid.shape[0], mid.shape[0] / 24.0, fps), flush=True)

            wav_path = None
            if audio is not None:
                wav_path = os.path.join(tmp, "full.wav")
                _write_wav(wav_path, audio["waveform"], audio["sample_rate"])

            def encode(pattern, dst, keep_sec, skip_sec=None, interp=False):
                cmd = [FFMPEG, "-y", "-v", "error", "-framerate", "24", "-i", pattern]
                if wav_path:
                    if skip_sec is not None:
                        cmd += ["-ss", "%.5f" % skip_sec, "-t", "%.5f" % keep_sec, "-i", wav_path]
                    else:
                        cmd += ["-t", "%.5f" % keep_sec, "-i", wav_path]
                vf = "scale=%d:%d,setsar=1,format=yuv420p" % (W, H)
                if interp and fps > 24.05:
                    # 24 → 高帧率：用运动插值补帧，别用 -r（那是重复帧，每 4~5 帧顿一下）
                    vf += (",minterpolate=fps=%.6f:mi_mode=mci:mc_mode=aobmc"
                           ":me_mode=bidir:vsbmc=1" % fps)
                cmd += ["-vf", vf, "-r", "%.6f" % fps, "-fps_mode", "cfr"]
                if wav_path:
                    # 音频比画面短时补静音，别用 -shortest：那样音频短一截就会把画面也砍掉
                    cmd += ["-af", "apad", "-c:a", "aac", "-b:a", "192k", "-ac", "2"]
                else:
                    cmd += ["-an"]
                cmd += ["-t", "%.5f" % keep_sec]
                cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "medium", dst]
                _run(cmd)

            mid_mp4 = os.path.join(tmp, "mid.mp4")
            encode(dump(mid, "mid"), mid_mp4, mid.shape[0] / 24.0, head / 24.0, interp=True)

            def norm(src, dst):
                sfps = probe_fps(src)
                vf = ("scale=%d:%d:force_original_aspect_ratio=decrease,"
                      "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p" % (W, H, W, H))
                if fps > sfps + 0.05:
                    # A/B 是原生的低帧率，目标更高时补帧，别用 -r（重复帧会顿）
                    vf += (",minterpolate=fps=%.6f:mi_mode=mci:mc_mode=aobmc"
                           ":me_mode=bidir:vsbmc=1" % fps)
                _run([FFMPEG, "-y", "-v", "error", "-i", src,
                      "-vf", vf,
                      "-r", "%.6f" % fps, "-fps_mode", "cfr",
                      "-c:v", "libx264", "-crf", "16",
                      "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                      dst])

            a_mp4 = os.path.join(tmp, "a.mp4")
            norm(a_path, a_mp4)
            parts = [a_mp4, mid_mp4]
            if not extend:
                b_mp4 = os.path.join(tmp, "b.mp4")
                norm(b_path, b_mp4)
                parts.append(b_mp4)

            lst = os.path.join(tmp, "list.txt")
            with open(lst, "w", encoding="utf-8") as f:
                for p in parts:
                    f.write("file '%s'\n" % p.replace("'", "'\\''"))

            final = os.path.join(out_root, name + ".mp4")
            # 最后一条也重编码，把三段的时间戳彻底拉齐（copy 拼接偶发段间空隙，播放会顿）
            _run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
                  "-vf", "setsar=1,format=yuv420p", "-r", "%.6f" % fps, "-fps_mode", "cfr",
                  "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                  "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                  "-movflags", "+faststart", final])

            mid_raw_out = ""
            if want_mid:
                mid_raw_out = os.path.join(out_root, name + "_中间段原片.mp4")
                encode(dump(images, "raw"), mid_raw_out, total / 24.0, interp=True)
                import shutil as _sh
                _sh.copyfile(mid_mp4, os.path.join(out_root, name + "_中间段掐帧.mp4"))

            demo = ""
            if want_demo:
                a_fps = probe_fps(a_path) or 24.0
                b_fps = (probe_fps(b_path) or 24.0) if b_path else 24.0
                a_sec = a_n / a_fps
                mid_sec = mid.shape[0] / 24.0
                b_sec = b_n / b_fps if b_n else 0.0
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
            if 22.5 <= fps <= 25.5:
                fps_hint = ("\n提示：%.0ffps 在 60Hz 屏上是 2.5:1 刷新，看着会一顿一顿（片子本身帧帧均匀）。"
                            "要顺就把「成片帧率」填 30。" % fps)
            if extend:
                report = ("成片 %s  %s 帧（%.2f 秒，%.0ffps）\n"
                          "A %d 帧 + 延长内容 %d 帧（%.2f 秒），尾部不锁\n"
                          "中间段生成 %d 帧，掐掉开头 %d 帧\n"
                          "其他文件：%s"
                          % (os.path.basename(final), info, int(info) / fps, fps,
                             a_n, mid.shape[0], mid.shape[0] / 24.0,
                             total, n_guide, others) + fps_hint)
            else:
                report = ("成片 %s  %s 帧（%.2f 秒，%.0ffps）\n"
                          "A %d 帧 + 中间段新内容 %d 帧（%.2f 秒）+ B %d 帧\n"
                          "中间段生成 %d 帧，掐掉头尾各 %d 帧\n"
                          "其他文件：%s"
                          % (os.path.basename(final), info, int(info) / fps, fps,
                             a_n, mid.shape[0], mid.shape[0] / 24.0, b_n,
                             total, n_guide, others) + fps_hint)
            ui = {"images": [{"filename": os.path.basename(final),
                              "subfolder": sub, "type": "output"}],
                  "animated": (True,)}
            return {"ui": ui, "result": (final, report)}
        finally:
            import shutil as _sh
            _sh.rmtree(tmp, ignore_errors=True)
