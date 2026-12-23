"""TelaBridge —— 用 Tela 引擎给前后两段视频补中间段。

和 H3Bridge 的差别：
  · H3 走 AddGuide，把引导帧 VAE 编码成带时间坐标的 latent token 塞进 conditioning，
    引导帧数被 FRAME_PER_TOKEN 卡死在 17k+5（5/22/39/56…）。
  · Tela 走 Ref2VA 的 Frame Pins，直接给「成片第几帧该长什么样」，
    帧号任意、帧数任意，不接 previous（不能和历史遮罩混用）。

所以这个包只负责两件事：从 A 尾 / B 头取帧并编号成 pins；把拼接要的参数打包给
H3BridgeConcat（跨包复用，类型名 H3BRIDGE 对上即可）。
"""
import os
import shutil
import subprocess

import numpy as np
import torch
import torch.nn.functional as F


def _find_bin(name):
    exe = shutil.which(name)
    if exe:
        return exe
    for cand in (
        r"D:\share\ffmpeg\bin\%s.exe" % name,
        r"C:\ffmpeg\bin\%s.exe" % name,
        os.path.join(os.path.dirname(__file__), "%s.exe" % name),
    ):
        if os.path.isfile(cand):
            return cand
    raise RuntimeError("找不到 %s" % name)


FFMPEG = _find_bin("ffmpeg")
FFPROBE = _find_bin("ffprobe")

# 引擎内部时间线固定 24fps；A/B 帧↔秒按各自源帧率。
ENGINE_FPS = 24.0


def _run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError("%s 失败:\n%s" % (os.path.basename(cmd[0]),
                                             p.stderr.decode("utf-8", "replace")[-1500:]))
    return p.stdout


def probe_video(path):
    path = _require_local_file(path, "视频")
    out = _run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=nb_frames,width,height,r_frame_rate,duration",
                "-of", "default=noprint_wrappers=1", path]).decode("utf-8", "replace")
    d = {}
    for line in out.strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    w = int(d.get("width", 0) or 0)
    h = int(d.get("height", 0) or 0)
    try:
        n = int(d.get("nb_frames", "0"))
    except ValueError:
        n = 0
    if n <= 0:
        rate = d.get("r_frame_rate", "24/1")
        try:
            num, den = rate.split("/")
            fps = float(num) / float(den or 1)
        except Exception:
            fps = 24.0
        n = int(round(float(d.get("duration", "0") or 0) * fps))
    return n, w, h


def probe_fps(path):
    """读源视频真实帧率。"""
    path = _require_local_file(path, "视频")
    out = _run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=r_frame_rate",
                "-of", "default=noprint_wrappers=1:nokey=1", path]).decode("utf-8", "replace").strip()
    try:
        num, den = out.split("/")
        return float(num) / float(den or 1)
    except Exception:
        return 24.0


def load_frames(path, start, count):
    n_total, w, h = probe_video(path)
    start = max(0, min(start, max(0, n_total - 1)))
    end = min(n_total, start + count)
    count = end - start
    if count <= 0:
        raise RuntimeError("取帧范围为空：%s start=%d" % (path, start))
    raw = _run([FFMPEG, "-v", "error", "-i", path,
                "-vf", "trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS" % (start, end),
                "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    need = count * w * h * 3
    if len(raw) < need:
        count = len(raw) // (w * h * 3)
        raw = raw[:count * w * h * 3]
    if count <= 0:
        raise RuntimeError("解不出帧：%s" % path)
    return np.frombuffer(raw, np.uint8).reshape(count, h, w, 3)


def to_tensor(arr, width, height):
    """uint8 [n,H,W,3] -> float32 [n,height,width,3]，尺寸统一到画布。"""
    t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    if t.shape[2] != height or t.shape[3] != width:
        t = F.interpolate(t, size=(height, width), mode="bicubic", align_corners=False)
    return t.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()


def _require_local_file(path, tag="视频"):
    """只接受本地已存在的文件：挡掉 http://、rtsp://、concat: 之类能被 ffmpeg 拉网络的写法。"""
    p = (path or "").strip().strip('"')
    if not p:
        raise RuntimeError("%s：路径是空的。" % tag)
    if "://" in p or p.lower().startswith(("concat:", "subfile:", "cache:")):
        raise RuntimeError("%s：只接受本地视频文件，不接受网络地址（%s）。" % (tag, p))
    if not os.path.isfile(p):
        raise RuntimeError("%s：文件不存在（%s）。" % (tag, p))
    return p


def safe_subdir(value, default="telabridge"):
    """输出子目录：只保留相对段，丢掉 . / .. / 盘符 / 绝对路径，保证落在 output 里。"""
    s = (value or "").strip().replace("\\", "/")
    if ":" in s.split("/")[0]:  # C:xxx 这种盘符写法
        s = s.split(":", 1)[1]
    parts = [x for x in s.split("/")
             if x and x not in (".", "..") and x.strip(".") != ""]
    s = "/".join(parts)
    return s or default


def safe_name(value, default=""):
    """文件名主干：去掉目录成分和非法字符，不允许多跳一级。"""
    s = (value or "").strip().strip("/\\")
    s = os.path.basename(s.replace("\\", "/"))
    s = "".join(ch for ch in s if ch not in '<>:"|?*' and ord(ch) >= 32)
    return s.strip(". ") or default


def output_dir(sub, default="telabridge"):
    """output/<安全子目录>，并校验解析后确实还在 output 根下面。"""
    import folder_paths
    root = folder_paths.get_output_directory()
    d = os.path.join(root, safe_subdir(sub, default))
    rp, dp = os.path.realpath(root), os.path.realpath(d)
    if dp != rp and not dp.startswith(rp + os.sep):
        raise RuntimeError("输出目录越界：%s" % sub)
    os.makedirs(dp, exist_ok=True)
    return dp


def video_path(v, tag="视频"):
    """VIDEO 对象 → 真实文件路径。只认 LoadVideo 这类输入，不接受裸路径字符串。"""
    if v is None:
        return ""
    if isinstance(v, str):
        raise RuntimeError("%s 不接受文件路径字符串，请接 LoadVideo 的视频输出。" % tag)
    getter = getattr(v, "get_stream_source", None)
    if getter is not None:
        src = getter()
        if isinstance(src, str):
            return _require_local_file(src, tag)
        import tempfile
        fd, p = tempfile.mkstemp(prefix="_telabridge_", suffix=".mp4")
        with os.fdopen(fd, "wb") as f:
            f.write(src.getvalue())
        return p
    raise RuntimeError("%s 的类型不认识：%s（应该是 LoadVideo 的输出）" % (tag, type(v)))


class TelaBridgePins:
    """A 尾 + B 头 → Tela Ref2VA 的帧号钉。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segment": ("H3SEG,TELASEG", {"tooltip": "From the Segment Size node: width, height, middle-segment frames and guide frames."}),
                "pins_per_side": ("INT", {"default": 5, "min": 0, "max": 40, "step": 1,
                                          "tooltip": "5 = MieTela multi-frame pins. 1 switches to first/last frame lock (no pins). "
                                                     "0 = inherit guide frames from the segment pack."}),
            },
            "optional": {
                "front_video": ("VIDEO", {"tooltip": "Pick a file with LoadVideo. Ignored when split_pack is connected."}),
                "back_video": ("VIDEO", {"tooltip": "Pick a file with LoadVideo. Ignored when split_pack is connected."}),
                "split_pack": ("TELASPLIT", {"tooltip": "Output of TelaBridge Split; takes precedence over the two video inputs."}),
                "back_start_frame": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1,
                                            "tooltip": "First frame of B used as the tail. Default 0."}),
            },
        }

    RETURN_TYPES = ("MIE_TELA_REF2VA_FRAME_PINS", "TELABRIDGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("frame_pins", "bridge_pack", "first_frame", "last_frame", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def run(self, segment, pins_per_side=5, **kw):
        seg = segment or {}
        if "total" not in seg:
            raise RuntimeError("segment is empty - connect the pack output of the Segment Size node.")
        split = kw.get("split_pack") or {}
        if split.get("a_path") and split.get("b_path"):
            # 分割包回写了按切点修正后的段参数（时长=0 时由起止点算出帧数），以它为准
            for k in ("total", "w", "h", "n_guide"):
                if k in split and split[k] is not None:
                    seg[k] = split[k]
            a_path, b_path = split["a_path"], split["b_path"]
            source = "long-video split"
        else:
            a_path = video_path(kw.get("front_video"), "front_video")
            b_path = video_path(kw.get("back_video"), "back_video")
            source = "two standalone clips" if b_path else "front clip only, extending forward"
        宽度 = int(seg["w"])
        高度 = int(seg["h"])
        中间段帧数 = int(seg["total"])
        if not a_path:
            raise RuntimeError("front_video is empty: connect split_pack, or pick a front clip with LoadVideo.")

        # A/B 就用各自的帧率（Split 切的时候就是源帧率）；独立接的两段也按各自容器帧率算
        a_fps = probe_fps(a_path)
        b_fps = probe_fps(b_path) if b_path else 0.0

        # 成片帧率：段参数里填了就用手填的，=0 就跟源视频
        out_fps = int(seg.get("out_fps", 0) or 0)
        src_fps = float(split.get("src_fps") or a_fps or 0)
        fps = float(out_fps) if out_fps > 0 else (src_fps if src_fps > 0 else 24.0)
        fps = max(1.0, min(120.0, fps))

        extend = not b_path          # 没有后段 = 延长模式：只钉开头，尾巴不锁
        total = int(中间段帧数)
        b_start = int(kw.get("back_start_frame", 0) or 0)
        want = int(pins_per_side) if int(pins_per_side) > 0 else int(seg.get("n_guide", 5))

        a_n, _, _ = probe_video(a_path)
        if extend:
            b_n = 0
            n = max(1, min(want, a_n, total // 2))
        else:
            b_n, _, _ = probe_video(b_path)
            n = max(1, min(want, a_n, b_n - b_start, total // 2))
        if n < want:
            print("[TelaBridge] pins_per_side reduced from %d to %d (source or middle segment is shorter)" % (want, n))

        a_start = a_n - n
        a_img = to_tensor(load_frames(a_path, a_start, n), 宽度, 高度)

        if extend:
            if n == 1:
                # 只锁一张：中间段第一帧 = A 末帧，后面自由长
                pins = ()
                first_img, last_img = a_img[0:1], None
                mode = "extend, first frame locked (1 pin per side)"
            else:
                # 开头 n 帧全钉住，尾部不钉 —— 这样模型是从 A 的末尾动作继续往下接
                pins = tuple((i, a_img[i:i + 1]) for i in range(n))
                first_img, last_img = None, None
                mode = "extend, first %d frames pinned (tail free)" % n
            a_sec = a_n / a_fps if a_fps > 0 else 0.0
            report = (
                "%s | source: %s\n"
                "A: %s, %d frames (%.2fs @%.2ffps), take %d-%d (%d frames) -> frames 0..%d\n"
                "B: not connected, tail unpinned, the model continues on its own\n"
                "Middle: %d frames (%.2fs at engine %gfps), drop first %d frames -> +%.2fs, final %.2fs"
                % (mode, source,
                   os.path.basename(a_path), a_n, a_sec, a_fps,
                   a_start, a_start + n - 1, n, n - 1,
                   total, total / ENGINE_FPS, ENGINE_FPS, n,
                   (total - n) / ENGINE_FPS, a_sec + (total - n) / ENGINE_FPS)
            )
        else:
            b_img = to_tensor(load_frames(b_path, b_start, n), 宽度, 高度)
            if n == 1:
                # 每边一帧 = 首尾帧模式，交给 Ref2VA 的 First/Last Frame 锁，不走 pins
                pins = ()
                first_img, last_img = a_img[0:1], b_img[0:1]
                mode = "first/last frame lock (1 pin per side)"
            else:
                # 帧号：A 尾钉在 0..n-1（中间段开头要接上 A 的末尾动作）
                #       B 头钉在 total-n..total-1（中间段结尾要长成 B 的开头）
                pins = tuple((i, a_img[i:i + 1]) for i in range(n))
                pins += tuple((total - n + j, b_img[j:j + 1]) for j in range(n))
                first_img, last_img = None, None
                mode = "frame pins (%d per side, %d total)" % (n, len(pins))
            a_sec = a_n / a_fps if a_fps > 0 else 0.0
            b_sec = b_n / b_fps if b_fps > 0 else 0.0
            report = (
                "%s | source: %s\n"
                "A: %s, %d frames (%.2fs @%.2ffps), take %d-%d (%d frames) -> frames 0..%d\n"
                "B: %s, %d frames (%.2fs @%.2ffps), take %d frames from frame %d -> frames %d..%d\n"
                "Middle: %d frames (%.2fs at engine %gfps), +%.2fs, total %.2fs"
                % (mode, source,
                   os.path.basename(a_path), a_n, a_sec, a_fps,
                   a_start, a_start + n - 1, n, n - 1,
                   os.path.basename(b_path), b_n, b_sec, b_fps,
                   b_start, n, total - n, total - 1,
                   total, total / ENGINE_FPS, ENGINE_FPS,
                   (total - 2 * n) / ENGINE_FPS, a_sec + (total - 2 * n) / ENGINE_FPS + b_sec)
            )

        pkg = {"a_path": a_path, "b_path": b_path, "a_n": a_n, "b_n": b_n,
               "n_guide": n, "b_start": b_start, "a_total": a_n,
               "total": total, "mode": "extend" if extend else "bridge",
               "fps": fps, "src_fps": src_fps, "out_fps": out_fps,
               "a_fps": a_fps, "b_fps": b_fps,
               "report": report}

        return (pins, pkg, first_img, last_img, report)


NODE_CLASS_MAPPINGS = {"TelaBridgePins": TelaBridgePins}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaBridgePins": "TelaBridge Pins (A tail + B head -> frame pins)",
}
