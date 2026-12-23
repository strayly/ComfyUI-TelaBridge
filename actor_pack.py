"""TelaActorPack —— 把角色的 refmod 分片目录合并成一个 Tela Persona Pack。

为什么需要它：
  MieTela 的 Persona Pack 只认单个 .safetensors（persona_pack.py 的 named_pack 返回一个路径），
  而 refmod 生成器常把同一角色存成 actorA8/p1..p8.safetensors 这种"一帧一片"的目录。
  这里把目录里所有分片沿时间轴 stack 成一片，写进 models/refmods/_packed/，再交给 Persona Pack。
"""
import glob
import json
import os
import struct

import torch


def _refmods_root():
    try:
        import folder_paths
        return os.path.join(folder_paths.models_dir, "refmods")
    except Exception:
        return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                            "models", "refmods")


def _read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n).decode("utf-8"))


def _load(path):
    from safetensors.torch import load_file
    meta = _read_header(path)
    raw = meta.pop("__metadata__", {}) or {}
    rm = {}
    if raw.get("refmod_meta"):
        try:
            rm = json.loads(raw["refmod_meta"])
        except Exception:
            rm = {}
    return load_file(path), rm


def _members(meta):
    """bundle 有 members，单片没有。"""
    m = meta.get("members")
    return m if isinstance(m, list) and m else None


def _visual_tensor(tensors):
    for key in ("latent", "ref_0", "visual"):
        if key in tensors:
            return tensors[key]
    for k, v in tensors.items():
        if v.dim() == 5:
            return v
    raise RuntimeError("no visual latent found in this refmod")


def resolve(spec):
    """目录 → 合并成一片；单文件 → 原样。返回 (路径, 报告行列表)。"""
    spec = (spec or "").strip().strip('"')
    if not spec:
        return "", ["actor_path is empty, no refmod used"]
    if "://" in spec or spec.lower().startswith(("http", "ftp", "file:")):
        raise RuntimeError("only local paths are accepted: %s" % spec)
    root = os.path.realpath(_refmods_root())
    real = os.path.realpath(spec)
    if real != root and not real.startswith(root + os.sep):
        raise RuntimeError("actor path must live under models/refmods (%s): %s" % (root, spec))
    if os.path.isfile(real):
        return real, ["single-file refmod: %s" % os.path.basename(real)]
    if not os.path.isdir(real):
        raise RuntimeError("actor path does not exist: %s" % spec)

    files = sorted(glob.glob(os.path.join(real, "*.safetensors")))
    if not files:
        raise RuntimeError("no .safetensors in this directory: %s" % spec)
    if len(files) == 1:
        return files[0], ["only 1 shard in the directory, using it directly: %s" % os.path.basename(files[0])]

    name = os.path.basename(os.path.normpath(real))
    out_dir = os.path.join(root, "_packed")
    os.makedirs(out_dir, exist_ok=True)
    # 文件名固定（不带时间戳），Persona Pack 里粘一次就一直有效；分片一变就重写
    out = os.path.join(out_dir, "%s_pack.safetensors" % name)
    stamp = max(int(os.path.getmtime(p)) for p in files)
    side = os.path.join(out_dir, "%s_pack.stamp" % name)
    lines = []
    if os.path.isfile(out) and os.path.isfile(side):
        try:
            if int(open(side).read().strip() or 0) == stamp:
                return out, ["reusing merged pack: %s (%d shards)" % (os.path.basename(out), len(files))]
        except Exception:
            pass

    lats, metas = [], []
    for p in files:
        t, m = _load(p)
        lats.append(_visual_tensor(t))
        metas.append(m)

    ref = metas[0]
    t0 = lats[0]
    if t0.dim() != 5:
        raise RuntimeError("unexpected shard latent dims: %s" % list(t0.shape))
    for i, t in enumerate(lats[1:], start=2):
        if list(t.shape[1:]) != list(t0.shape[1:]):
            raise RuntimeError("shard %d shape %s does not match shard 1 %s"
                               % (i, list(t.shape), list(t0.shape)))
    stacked = torch.cat([t.to(torch.float16) for t in lats], dim=2).contiguous()

    h, w = int(t0.shape[-2]), int(t0.shape[-1])
    tl = int(stacked.shape[2])
    desc = ref.get("description") or ""
    meta = {
        "_format_version": int(ref.get("_format_version", 5)),
        "name": name,
        "kind": "video",
        "latent_h": h, "latent_w": w, "latent_t": tl,
        "mode": ref.get("mode", "encode"),
        "source": "stack",
        "source_shape": " + ".join("1x%dx%d" % (h, w) for _ in lats),
        "pool": ref.get("pool", ""),
        "optimize_steps": int(ref.get("optimize_steps", 0) or 0),
        "tags": ["%d img, 0 vid" % len(lats)],
        "description": desc,
        "concept_type": ref.get("concept_type", "identity"),
        "sample_rate": int(ref.get("sample_rate", 32000) or 32000),
    }
    from safetensors.torch import save_file
    save_file({"latent": stacked}, out,
              metadata={"refmod_meta": json.dumps(meta, ensure_ascii=False)})
    open(side, "w").write(str(stamp))
    lines.append("merged %d shards -> %s" % (len(lats), os.path.basename(out)))
    lines.append("latent %s (%d frames)" % (list(stacked.shape), tl))
    lines.append("actor description: %s" % (desc[:80] if desc else "(none)"))
    return out, lines


class TelaActorPack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "actor_path": ("STRING", {"default": os.path.join(_refmods_root(), "actorA8"),
                                      "tooltip": "refmod directory under models/refmods (p1..p8 shards are merged automatically) or a single .safetensors there. Paths outside models/refmods are rejected."}),
            "enabled": ("BOOLEAN", {"default": True,
                                    "tooltip": "Off = no actor attached, plain Ref2VA with reference image/video."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("Persona Pack", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3 / TelaBridge"

    def run(self, actor_path="", enabled=True):
        if not enabled:
            return "", "actor disabled (Persona Pack left empty)"
        path, lines = resolve(actor_path)
        return path, "\n".join(lines)


NODE_CLASS_MAPPINGS = {"TelaActorPack": TelaActorPack}
NODE_DISPLAY_NAME_MAPPINGS = {"TelaActorPack": "TelaBridge Actor Pack (refmod shards -> Persona Pack)"}
