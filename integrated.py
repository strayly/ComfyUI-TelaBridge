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

from .nodes import (probe_video, probe_fps, video_path, load_frames, to_tensor)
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
        raise RuntimeError("前段视频没接上。")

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
        print("[TelaBridge] 每边钉帧数从 %d 收到 %d（受素材长度或中间段长度限制）" % (want, n))

    a_start = max(0, a_keep - n)
    a_img = to_tensor(load_frames(a_path, a_start, n), 宽度, 高度)

    if extend:
        if n == 1:
            pins = ()
            first_img, last_img = a_img[0:1], None
            mode = "单段延长·只锁首帧（每边 1 帧）"
        else:
            pins = tuple((i, a_img[i:i + 1]) for i in range(n))
            first_img, last_img = None, None
            mode = "单段延长·开头钉 %d 帧（尾部不锁）" % n
        a_sec = a_keep / a_fps if a_fps > 0 else 0.0
        report = (
            "%s｜来源：%s\n"
            "A：%s 共 %d 帧（%.2fs@%.2ffps），舍弃末尾 %d 帧，保留 0..%d；钉 %d-%d（%d 帧）→ 帧 0..%d\n"
            "B：没接，尾部不锁，模型自己往下续\n"
            "中间段 %d 帧（%.2f 秒，引擎 %gfps），掐掉开头 %d 帧后新增 %.2f 秒，成片 %.2f 秒"
            % (mode, "两条现成视频" if not extend else "只有前段",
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
            mode = "首尾帧（每边 1 帧）"
        else:
            pins = tuple((i, a_img[i:i + 1]) for i in range(n))
            pins += tuple((total - n + j, b_img[j:j + 1]) for j in range(n))
            first_img, last_img = None, None
            mode = "帧号钉（每边 %d 帧，共 %d 个）" % (n, len(pins))
        a_sec = a_keep / a_fps if a_fps > 0 else 0.0
        b_sec = b_keep / b_fps if b_fps > 0 else 0.0
        report = (
            "%s｜来源：两条现成视频\n"
            "A：%s 共 %d 帧（%.2fs@%.2ffps），舍弃末尾 %d 帧，保留 0..%d；钉 %d-%d（%d 帧）→ 帧 0..%d\n"
            "B：%s 共 %d 帧（%.2fs@%.2ffps），舍弃开头 %d 帧，保留 %d..%d；钉 %d-%d（%d 帧）→ 帧 %d..%d\n"
            "中间段 %d 帧（%.2f 秒，引擎 %gfps），成片新增 %.2f 秒，总时长 %.2f 秒"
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
                "开始时间秒": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 600.0, "step": 0.1,
                                   "tooltip": "中间段（要重新生成的那块）从第几秒开始"}),
                "结束时间秒": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.1,
                                   "tooltip": "中间段到第几秒结束。「重新生成时长」填 0 时，空洞长度 = 结束−开始；"
                                              "填了正数，这里填 0 即可（结束点自动 = 开始+时长）"}),
                "重新生成时长秒": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 200.0, "step": 0.1,
                                      "tooltip": "中间段实际占几秒。填 0 = 由结束−开始决定；填正数就用这个时长"}),
                "引导帧数": ("INT", {"default": 5, "min": 1, "max": 40, "step": 1,
                               "tooltip": "每边钉几帧。1 = 首尾帧锁，≥2 = 多帧钉"}),
                "成片帧率": ("INT", {"default": 0, "min": 0, "max": 120, "step": 1,
                                "tooltip": "0 = 跟源片帧率；填了数才强制，不一致时 A/B 自动转成这个帧率"}),
            },
            "optional": {
                "长视频线": ("VIDEO", {"tooltip": "接 LoadVideo 上传/预览的长视频"}),
                "输出文件夹": ("STRING", {"default": "_split",
                                    "tooltip": "ComfyUI/output 下的子目录，切出来的 A/B 放这里"}),
                "只演练": ("BOOLEAN", {"default": False,
                                   "tooltip": "只报切点和帧号，不切文件、不出钉帧，先确认切点"}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "TELASEG", "TELASPLIT",
                     "MIE_TELA_REF2VA_FRAME_PINS", "TELABRIDGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("宽度", "高度", "中间段帧数", "段参数包", "分割包",
                    "frame_pins", "桥接包", "首帧", "尾帧", "报告")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def run(self, 开始时间秒=6.0, 结束时间秒=0.0, 重新生成时长秒=0.0,
            引导帧数=5, 成片帧率=0, 长视频线=None, 输出文件夹="_split", 只演练=False):
        src = _resolve(长视频线, "长视频")
        if not src or not os.path.isfile(src):
            raise RuntimeError("长视频没接上：用 LoadVideo 接到「长视频线」。")

        src_fps = probe_fps(src)
        n, sw, sh = probe_video(src)
        dur = n / src_fps if src_fps > 0 else 0.0

        out_fps_cfg = int(成片帧率 or 0)
        target_fps = float(out_fps_cfg) if out_fps_cfg > 0 else float(src_fps)
        target_fps = max(1.0, min(120.0, target_fps))
        if out_fps_cfg > 0 and abs(target_fps - src_fps) >= 0.05:
            fps_note = "源 %.2ffps → 手填 %g fps，A/B 切的时候自动转成 %g\n" % (src_fps, target_fps, target_fps)
        else:
            fps_note = "源 %.2ffps，A/B 原样切不转码\n" % src_fps

        t0 = max(0.0, float(开始时间秒))
        t1_cfg = float(结束时间秒 or 0)
        sec_cfg = float(重新生成时长秒 or 0)
        auto_sec = sec_cfg <= 0.0
        if auto_sec:
            if t1_cfg <= t0:
                raise RuntimeError("「重新生成时长」填 0（切点模式）下，「结束时间秒」必须大于「开始时间秒」。")
            seg_sec = t1_cfg - t0
            t1 = t1_cfg
            sec_source = "切点决定（%.2f → %.2f）" % (t0, t1)
        else:
            seg_sec = sec_cfg
            t1 = t0 + seg_sec
            sec_source = "填写时长 %.2f 秒" % seg_sec
        if seg_sec <= 0:
            raise RuntimeError("中间段时长为 0：要么填「重新生成时长」，要么把结束点挪到开始之后。")

        n_guide = snap_guide(引导帧数)
        total = _seg_total(seg_sec, n_guide)
        w, h = _snap32(sw or 544), _snap32(sh or 960)

        if t0 * target_fps < 1:
            raise RuntimeError("开始时间 %.2f 秒太靠前，前段至少留 1 帧。" % t0)
        if t1 >= dur:
            raise RuntimeError(
                "切点越界：长视频 %d 帧（%.2f 秒，%.2ffps），中间段从 %.2f 秒起、占 %.2f 秒，"
                "后段就没了。把开始点往前挪、结束点往前收，或把时长调短。"
                % (n, dur, src_fps, t0, seg_sec, total))

        seg = {"total": total, "n_guide": n_guide, "sec": seg_sec, "auto_sec": False,
               "w": w, "h": h, "out_fps": out_fps_cfg}

        a_frames = int(round(t0 * target_fps))
        b_frames = int(round((dur - t1) * target_fps))
        head = (
            "源：%s  %d 帧（%.2f 秒，容器 %.2ffps）%d×%d\n"
            "前段 A：0 – %.2f 秒（%d 帧 @%g）\n"
            "空洞  ：%.2f – %.2f 秒（%s，Tela 生成 %d 帧 = %.2f 秒）← 这段交给 Tela 生成\n"
            "后段 B：%.2f – %.2f 秒（%d 帧 @%g）\n"
            % (os.path.basename(src), n, dur, src_fps, sw, sh,
               t0, a_frames, target_fps,
               t0, t1, sec_source, total, seg_sec,
               t1, dur, b_frames, target_fps)
        )

        if 只演练:
            split_pkg = {"a_path": "", "b_path": "", "src_fps": src_fps, "out_fps": out_fps_cfg,
                         "seg": seg, "total": total, "w": w, "h": h, "n_guide": n_guide,
                         "src_path": src, "hole_t0": t0, "hole_t1": t1,
                         "src_has_audio": bool(_has_audio(src))}
            drill = head + fps_note + "（只演练，没切文件、没出钉帧）"
            return (w, h, total, seg, split_pkg, (), {}, None, None, drill)

        import time
        sub = (输出文件夹 or "_split").strip().strip("/\\") or "_split"
        out_root = os.path.join(folder_paths.get_output_directory(), sub)
        os.makedirs(out_root, exist_ok=True)
        base = os.path.splitext(os.path.basename(src))[0]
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
        report = head + fps_note + "A → %s\nB → %s\n音频：%s\n\n%s" % (
            os.path.basename(a_dst), os.path.basename(b_dst),
            "保留" if audio else "源无音轨", pins_report)
        print("[TelaBridgeLongSegment]\n" + report)
        return (w, h, total, seg, split_pkg, pins, pkg, first_img, last_img, report)


class TelaBridgeTwoClip:
    """前后两段现成视频：前段倒数秒 / 后段起始秒定位钉帧窗口，后段可空 = 延长。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "重新生成时长秒": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 200.0, "step": 0.1,
                                      "tooltip": "中间段实际占几秒（两段模式必须填正数）"}),
                "引导帧数": ("INT", {"default": 5, "min": 1, "max": 40, "step": 1,
                               "tooltip": "每边钉几帧。1 = 首尾帧锁，≥2 = 多帧钉"}),
                "成片帧率": ("INT", {"default": 0, "min": 0, "max": 120, "step": 1,
                                "tooltip": "0 = 跟前段帧率；填了数才强制"}),
            },
            "optional": {
                "前段视频线": ("VIDEO", {"tooltip": "接 LoadVideo 上传/预览的前段素材"}),
                "后段视频线": ("VIDEO", {"tooltip": "接 LoadVideo；不接 = 只有前段，往后延长"}),
                "前段倒数秒": ("FLOAT", {"default": 0.0, "min": -300.0, "max": 300.0, "step": 0.1,
                                   "tooltip": "舍弃前段末尾几秒（0 = 不舍弃）。填正数或负数都按绝对值算，"
                                              "例如前段 20 秒填 2（或 -2），最后 2 秒不进成片，"
                                              "从第 18 秒处的尾帧续接新段。"}),
                "后段起始秒": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 300.0, "step": 0.1,
                                   "tooltip": "舍弃后段开头几秒（0 = 不舍弃）。填 2 = 跳过后段前 2 秒，"
                                              "从第 2 秒处起钉并接进成片。"}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "TELASEG",
                     "MIE_TELA_REF2VA_FRAME_PINS", "TELABRIDGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("宽度", "高度", "中间段帧数", "段参数包",
                    "frame_pins", "桥接包", "首帧", "尾帧", "报告")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def run(self, 重新生成时长秒=4.0, 引导帧数=5, 成片帧率=0,
            前段视频线=None, 后段视频线=None,
            前段倒数秒=0.0, 后段起始秒=0.0):
        a_path = _resolve(前段视频线, "前段视频")
        if not a_path or not os.path.isfile(a_path):
            raise RuntimeError("前段视频没接上：用 LoadVideo 接到「前段视频线」。")

        b_path = _resolve(后段视频线, "后段视频")
        if b_path and not os.path.isfile(b_path):
            raise RuntimeError("后段视频不存在：%s" % b_path)

        a_n, sw, sh = probe_video(a_path)
        a_fps = probe_fps(a_path)
        w, h = _snap32(sw or 544), _snap32(sh or 960)

        seg_sec = float(重新生成时长秒)
        if seg_sec <= 0:
            raise RuntimeError("两段模式下「重新生成时长秒」必须填正数。")
        n_guide = snap_guide(引导帧数)
        total = _seg_total(seg_sec, n_guide)
        out_fps_cfg = int(成片帧率 or 0)

        seg = {"total": total, "n_guide": n_guide, "sec": seg_sec, "auto_sec": False,
               "w": w, "h": h, "out_fps": out_fps_cfg}

        a_drop_sec = abs(float(前段倒数秒))
        b_drop_sec = max(0.0, float(后段起始秒))
        a_drop_frames = int(round(a_drop_sec * a_fps))
        b_fps = probe_fps(b_path) if b_path else 0.0
        b_drop_frames = int(round(b_drop_sec * b_fps)) if b_path else 0

        pins, pkg, first_img, last_img, report = _build_pins(
            seg, a_path, b_path, a_drop_frames=a_drop_frames, b_drop_frames=b_drop_frames,
            src_fps=a_fps)
        head = "%d×%d｜时长 %.2f 秒｜生成 %d 帧｜成片 %s\n" % (
            w, h, seg_sec, total, "跟源" if out_fps_cfg <= 0 else "%dfps" % out_fps_cfg)
        print("[TelaBridgeTwoClip]\n" + head + report)
        return (w, h, total, seg, pins, pkg, first_img, last_img, head + report)


NODE_CLASS_MAPPINGS = {
    "TelaBridgeLongSegment": TelaBridgeLongSegment,
    "TelaBridgeTwoClip": TelaBridgeTwoClip,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaBridgeLongSegment": "Tela 整合·长视频挖洞（开始/结束秒 → 帧钉+桥接包）",
    "TelaBridgeTwoClip": "Tela 整合·前后两段衔接（前段倒数/后段起始 → 帧钉+桥接包）",
}
