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

from .nodes import (FFMPEG, FFPROBE, _run, probe_fps, probe_video, video_path)
from .base_nodes import snap_len, snap_guide, ENGINE_FPS


def _video_out(path):
    from comfy_api.input_impl import VideoFromFile
    return VideoFromFile(path)


# ---------------------------------------------------------------- 段参数 / 拼接

from .base_nodes import TelaConcat, TelaSegSize

_SEG = {"TelaSegSize": TelaSegSize, "TelaConcat": TelaConcat}
_SEG_NAMES = {
    "TelaSegSize": "Tela 段参数（时长秒 + 引导帧数 → 宽高帧数；宽高自动跟源视频）",
    "TelaConcat": "Tela 桥接·拼接成片（A + 中间段 + B / 只有 A 时延长）",
}


# ---------------------------------------------------------------- 长视频按秒切


def _has_audio(path):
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
                "段参数包": ("H3SEG,TELASEG", {"tooltip": "接「段参数」。时长填 0 时由下面的起止切点决定；填了正数就用段参数时长"}),
                "长视频": ("VIDEO", {"tooltip": "接 LoadVideo 选完整那条片子，A 从 0 秒起，B 到结尾"}),
                "中间段起点秒": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 600.0, "step": 0.1,
                                     "tooltip": "中间段（要被重新生成的那块）从第几秒开始"}),
                "中间段结束秒": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.1,
                                     "tooltip": "中间段到第几秒结束。段参数时长=0 时，空洞长度 = 结束−起点；"
                                                "段参数填了时长，这里填 0 即可（结束点自动跟起点+时长）"}),
            },
            "optional": {
                "输出文件夹": ("STRING", {"default": "_split",
                                    "tooltip": "ComfyUI/output 下的子目录，切出来的 A/B 放这里"}),
                "只演练": ("BOOLEAN", {"default": False,
                                   "tooltip": "只报帧号不切文件，先确认切点对不对"}),
            },
        }

    RETURN_TYPES = ("TELASPLIT", "INT", "STRING")
    RETURN_NAMES = ("分割包", "中间段帧数", "报告")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def run(self, 段参数包, 长视频, 中间段起点秒=6.0, 中间段结束秒=0.0,
            输出文件夹="_split", 只演练=False):
        seg = 段参数包 or {}
        if "total" not in seg:
            raise RuntimeError("段参数包是空的，把「段参数」的段参数包接进来。")
        src = video_path(长视频, "长视频")
        if not src or not os.path.isfile(src):
            raise RuntimeError("长视频没接上，用 LoadVideo 选一条片子。")

        # 切点按「秒」算；A/B 用源片自己的帧率（源 30 就 30、源 24 就 24，不做任何降帧/去重）
        src_fps = probe_fps(src)
        n, sw, sh = probe_video(src)
        dur = n / src_fps if src_fps > 0 else 0.0
        out_fps_cfg = int(seg.get("out_fps", 0) or 0)
        target_fps = float(out_fps_cfg) if out_fps_cfg > 0 else float(src_fps)
        target_fps = max(1.0, min(120.0, target_fps))
        base_fps = target_fps
        if out_fps_cfg > 0 and abs(target_fps - src_fps) >= 0.05:
            fps_note = ("源 %.2ffps → 手填 %g fps，A/B 切的时候自动转成 %g\n"
                        % (src_fps, target_fps, target_fps))
        else:
            fps_note = "源 %.2ffps，A/B 原样切不转码\n" % src_fps

        t0 = max(0.0, float(中间段起点秒))
        t1_cfg = float(中间段结束秒 or 0)
        sec_cfg = float(seg.get("sec", 0) or 0)
        auto_sec = bool(seg.get("auto_sec", sec_cfg <= 0.0))
        if auto_sec:
            # 段参数时长=0：空洞长度 = 结束点 − 起始点
            if t1_cfg <= t0:
                raise RuntimeError("段参数时长=0（切点模式）下，「中间段结束秒」必须大于「中间段起点秒」。")
            seg_sec = t1_cfg - t0
            t1 = t1_cfg
            sec_source = "切点决定（%.2f → %.2f）" % (t0, t1)
        else:
            seg_sec = sec_cfg
            t1 = t0 + seg_sec
            sec_source = "段参数填写 %.2f 秒" % seg_sec
        if seg_sec <= 0:
            raise RuntimeError("中间段时长为 0：要么在段参数填时长秒，要么把结束点挪到起点之后。")

        n_guide = snap_guide(int(seg.get("n_guide", 5) or 5))
        total = snap_len(int(round(seg_sec * ENGINE_FPS)) + 2 * n_guide)
        if total < 2 * n_guide + 1:
            total = snap_len(2 * n_guide + 18)
        total = min(total, 3600)

        if t0 * target_fps < 1:
            raise RuntimeError("中间段起点 %.2f 秒太靠前，前段至少留 1 帧。" % t0)
        if t1 >= dur:
            raise RuntimeError(
                "切点越界：长视频 %d 帧（%.2f 秒，%.2ffps），中间段从 %.2f 秒起、占 %.2f 秒，"
                "后段就没了。把起点往前挪、结束点往前收，或把段参数时长调短。"
                % (n, dur, src_fps, t0, seg_sec, total))

        a_frames = int(round(t0 * base_fps))
        b_frames = int(round((dur - t1) * base_fps))
        seg_out = {**seg, "total": total, "sec": seg_sec, "n_guide": n_guide, "auto_sec": False}
        head = fps_note + (
            "源：%s  %d 帧（%.2f 秒，容器 %.2ffps）%d×%d\n"
            "前段 A：0 – %.2f 秒（%d 帧 @%g）\n"
            "空洞  ：%.2f – %.2f 秒（%s，Tela 生成 %d 帧 = %.2f 秒）← 这段交给 Tela 生成\n"
            "后段 B：%.2f – %.2f 秒（%d 帧 @%g）\n"
            % (os.path.basename(src), n, dur, src_fps, sw, sh,
               t0, a_frames, base_fps,
               t0, t1, sec_source, total, seg_sec,
               t1, dur, b_frames, base_fps)
        )
        if 只演练:
            return ({"a_path": "", "b_path": "", "src_fps": src_fps,
                     "out_fps": int(seg.get("out_fps", 0) or 0),
                     "seg": seg_out, "total": total, "w": seg.get("w"), "h": seg.get("h"),
                     "n_guide": n_guide,
                     "report": head + "（只演练，没有切文件）"},
                    total,
                    head + "（只演练，没有切文件）")

        sub = (输出文件夹 or "_split").strip().strip("/\\") or "_split"
        out_root = os.path.join(folder_paths.get_output_directory(), sub)
        os.makedirs(out_root, exist_ok=True)
        base = os.path.splitext(os.path.basename(src))[0]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        a_dst = os.path.join(out_root, "%s_A_%s.mp4" % (base, stamp))
        b_dst = os.path.join(out_root, "%s_B_%s.mp4" % (base, stamp))
        audio = _has_audio(src)
        cut_frames(src, a_dst, 0.0, t0, audio, base_fps)
        cut_frames(src, b_dst, t1, dur, audio, base_fps)

        report = head + "A → %s\nB → %s\n音频：%s" % (
            os.path.basename(a_dst), os.path.basename(b_dst), "保留" if audio else "源无音轨")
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
                "输出文件夹": ("STRING", {"default": "telabridge",
                                    "tooltip": "ComfyUI/output 下的子目录名"}),
                "文件名": ("STRING", {"default": "",
                                  "tooltip": "留空 = 自动按时间戳命名；填了也会在后面加时间戳"}),
                "帧率": ("INT", {"default": 0, "min": 0, "max": 120, "step": 1,
                              "tooltip": "0 = 按生成段原生帧率原样存（Tela 出片是 24fps）；"
                                         "填 25/30/60 = 存的时候补到该帧率"}),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("视频路径", "报告")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"
    OUTPUT_NODE = True

    def run(self, images, 输出文件夹="telabridge", 文件名="", 帧率=0, audio=None):
        n = int(images.shape[0])
        H, W = int(images.shape[1]), int(images.shape[2])
        fps = float(帧率 or 24)
        fps = max(1.0, min(120.0, fps))
        sub = (输出文件夹 or "telabridge").strip().strip("/\\") or "telabridge"
        base = (文件名 or "").strip().strip("/\\")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = ("%s_%s" % (base, stamp)) if base else ("video_%s" % stamp)
        out_root = os.path.join(folder_paths.get_output_directory(), sub)
        os.makedirs(out_root, exist_ok=True)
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
                raise RuntimeError("编码失败：\n%s" % err[-1200:])
        finally:
            import shutil as _sh
            _sh.rmtree(tmp, ignore_errors=True)

        report = "%s  %d 帧（%.2f 秒，%.0ffps）%d×%d%s" % (
            os.path.basename(dst), n, n / fps, fps, W, H, "，含音轨" if wav else "，无音轨")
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
    "TelaBridgeSplit": "Tela 桥接·长视频按秒切（空洞前后 → A/B）",
    "TelaSaveVideo": "Tela 桥接·存视频并播放",
    **_SEG_NAMES,
}
