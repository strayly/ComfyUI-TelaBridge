# ComfyUI-TelaBridge

Fill the gap between two video clips with the Tela engine (MiniMax H3 Ref2VA) — or extend a single clip forward.

🌏 [简体中文](README.md) | [English](README_en.md)

> **v2.0.0: the UI is English-only.** Node titles and every input/output name are now English, as required for ComfyUI-Manager listing; translations go through ComfyUI's official `locales/` mechanism (`locales/zh/nodeDefs.json` keeps the Chinese UI).
>
> Workflows built before 2.0.0 keep their links but **widget values may be reset to defaults** — set the parameters once more. The bundled example workflows are already updated.

---

## Why

The usual way to bridge two clips is first/last frame conditioning: hand the model two stills and let it guess the motion in between. Ask for anything longer than a second and it collapses — legs pumping in place, the subject walking behind the bicycle instead of onto it.

Tela's Ref2VA supports **Frame Pins**: you tell it what the generated segment should look like at frame 0, frame 1, … frame 96. Any frame indices, any count. TelaBridge connects that to two existing clips:

- take **n frames from the end of A**, pin them at `0..n-1`
- take **n frames from the start of B**, pin them at `total-n..total-1`
- generate, drop the duplicated head/tail frames, concat `A + new content + B`

One continuous take. No hard cut, no repeated frames.

<p align="center">
  <img src="docs/pins5_vs_lock1.jpg" width="900">
</p>

Top row: 5 pins per side — walk, grab the handlebar, swing the leg over the frame, sit down, ride off. Bottom row: 1 pin per side (degenerates to first/last frame lock) — the leg stops mid-air. Same clips, same seed.

---

## Nodes

All under `MiniMax H3 / TelaBridge`. This package is self-contained; ComfyUI-H3Bridge is not required.

### Integrated nodes (use these in new workflows)

| Node | What it does |
|---|---|
| `TelaBridgeLongSegment` | One long clip: start/end seconds, regenerate duration, guide frames, fps all on one node. Cuts A/B by the cut points and outputs frame pins, bridge bag and first/last frames directly |
| `TelaBridgeTwoClip` | Two ready clips: `front_trim_seconds` (discard that many seconds from the end, default 0), `back_skip_seconds` (discard that many seconds from the head, default 0), plus `regen_seconds` / `guide_frames` / `output_fps`. Leave B empty to extend |

### Legacy nodes (kept for old workflows)

| Node | What it does |
|---|---|
| `TelaSegSize` | Seconds + guide frames → width / height / segment length / param bag |
| `TelaBridgePins` | Reads A's tail and B's head, numbers them into Frame Pins. No B → extension mode |
| `TelaBridgeSplit` | For one long clip: cut out a hole at a given second, output the before/after parts |
| `TelaConcat` | Drops the duplicated head/tail frames, concats the result, plays it right on the node |
| `TelaSaveVideo` | IMAGE(+AUDIO) → mp4 through a rawvideo pipe; much faster than dumping PNGs |
| `TelaActorPack` | Packs a refmod shard directory (`p1..p8.safetensors`) into a single Persona Pack |

Width, height, segment length and hole duration all travel down one wire from the segment node. All three video inputs are `LoadVideo` pickers — no typing file paths.

> **Video inputs come only from LoadVideo wires**: the integrated nodes no longer expose file dropdowns. Long / front / back clips are attached through standalone `LoadVideo` upload/preview nodes; a missing wire raises an explicit "wire the LoadVideo" error.
>
> **Per-segment audio (`TelaConcat`)**:
> - **`ab_audio`**: `keep_source_audio` (keep each source clip's audio) or `silent` (mute both).
> - **Middle-segment audio**: `middle_audio` = `model_audio` (default, uses the sampler's AUDIO so the voice matches the new middle lips) / `silent` / `keep_source_audio` (long-hole mode cuts the source window; two-clip mode splices A tail + B head with a fade). Background carries over, but original voice will not match the new lip movement.
> - Voice and background are mixed in one track; this node does not separate them. To swap music while keeping speech, run vocal separation (UVR / Demucs) externally first.

---

## Two modes

### 1. Bridge two clips

```
SegSize ─┬─ w/h/length → empty latent
         └─ param bag ──→ Pins
LoadVideo(A) ──→ Pins ─┬─ frame_pins → Ref2VA References → sampler
LoadVideo(B) ──→ Pins ─┴─ bridge bag ─→ Concat → final mp4
```

If you only have one long clip and want to redo a slice of it, wire `TelaBridgeSplit` into the `分割包` input and disconnect both `LoadVideo`s:

```
LoadVideo(long clip) → Split ─ hole bag ─→ Pins
```

The hole duration is not entered twice — it comes from the segment node.

### 2. Extend a single clip

Leave the B input empty. The node switches to extension mode: pin A's tail at the start of the generated segment, **lock nothing at the end**, and let the model continue from A's last motion. Only the leading n frames are dropped when concatenating.

<p align="center">
  <img src="docs/extend_prompt_scene.jpg" width="900">
</p>

⚠️ **In extension mode the prompt must describe the scene that A is in.** Same A above (a grey-brick alley): the top row used a seaside prompt and the whole 4 seconds jumped to the coast, bicycle and all. The bottom row described the alley and got the same alley back. Pins only guarantee the first frame matches — the scene is entirely up to the prompt.

---

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/strayly/ComfyUI-TelaBridge.git
```

Restart ComfyUI, refresh the workflow panel, search `Tela` for the three examples.

Requirements:

1. A reasonably recent **ComfyUI** (uses `comfy_api.input_impl.VideoFromFile`)
2. **[ComfyUI-Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela)** — provides `MieTelaRef2VASamplerV2`, `MieTelaRef2VAReferences`, `MieTelaH3Models` and the Frame Pins type
3. **ffmpeg / ffprobe** on PATH (or in `C:\ffmpeg\bin`). On Windows, the essentials build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) works
4. **Tela engine + MiniMax H3 weights** — see the Mie-Tela docs. Tested here with `minimax_h3_ref2va_pruned_int8_convrot` + `minimax_h3_video_vae_int8_convrot` (**not** the `_fp16` one, it raises a dtype error) + `minimax_h3_audio_vae_fp32`

---

## Workflows

Three JSONs in `workflows/`:

| File | Nodes | Purpose |
|---|---|---|
| `bridge_two_clips.json` | 13 | Bridge mode. Keep the split node wired for long-clip mode, or disconnect it for two ready-made files |
| `extend_single_clip.json` | 10 | Single clip, extend forward |
| `longform_window.json` | 8 | Sliding-window mode: one prompt, one long take, no stitching |

Drop your clips into `ComfyUI/input/` and they show up in the `LoadVideo` dropdowns.

---

## Parameters

| Param | Default | Notes |
|---|---|---|
| `pins_per_side` | 5 | 5 = multi-frame pins. 1 switches to First/Last frame locking instead. 0 = follow the segment node |
| `segment_seconds` | 4.0 | Actual length in the final cut. Frame count snaps to 17k+5 (5/22/39…) |
| `back_start_frame` | 0 | Where B's tail starts. Rarely touched |
| `start_seconds` | 6.0 | Long-clip mode: where the hole begins |
| `dry_run` | false | Report frame indices without cutting files |
| `output_fps` | 0 | 0 = follow the source clip (30 fps in → 30 fps out). 24/25/30/48/60 to force it. The generated segment always runs on a 24 fps internal timeline; this only affects the final cut |
| `fps` (TelaSaveVideo) | 0 | For the windowed long-form mode. 0 = 24 fps, 30/60 = write at that rate |

### 5 pins vs 1 pin

Same clips, same 4-second hole, 544×960, 6 steps `pika_6`, RTX 5060 Ti 16G:

| | Total | DiT | Output | Motion |
|---|---|---|---|---|
| 5 pins/side | 181.0 s | 167.9 s | 591 f / 24.69 s | complete |
| 1 pin/side | 111.7 s | 95.9 s | 600 f / 25.02 s | 38% faster, motion stalls |

Use 5 if the motion matters, use 1 when you are only iterating on the look. 22 pins/side was also tried: 702 s (4.3×), steadier seam, same exaggerated leg lift — not worth it.

---

## Numbers from real runs

- Sliding window: 294 frames / 12.25 s, 193 s of model time, ≈15.8 s per output second
- Extension: 12 s clip + 4 s continuation = 16.2 s output
- All stitching goes through ffmpeg rawvideo pipes and `concat` — no PNG round-trip

<p align="center">
  <img src="docs/window_drift.jpg" width="900">
</p>

Frames sampled across window boundaries in the long-take run. Frames 5 and 6 grow a city skyline that then disappears — avoid "she turns and looks away" style beats in long-take prompts, the model will happily invent what she is looking at.

---

## Known limits

- **Extension drifts.** Without a tail anchor, wall texture and lighting slowly change. Fine for ~4 s, noticeable past 10 s. For longer, cut a B clip and use bridge mode, or extend in chunks and re-pin from the previous output's last frame.
- **1-pin locking stalls motion.** Two stills are not enough to describe a transition.
- **`persona_pack` cannot be wired.** That input is a socketless widget in Mie-Tela; copy the path from `TelaActorPack`'s output by hand.
- **Frame Pins and First/Last Frame are mutually exclusive.** Mie-Tela's `validate_frame_pins` rejects pinning a frame that is already locked.
- **Length snaps to 17k+5.** "4.0 s" is really 107 frames (4.46 s), not 96.
- **A/B segments follow the output fps automatically.** The generated segment always runs on a 24 fps internal timeline; A and B are resampled at cut time — set 24 while the source is 30 fps and it converts; set 30 while the source is already 30 and it cuts as-is with no conversion. Output fps 0 means follow the source. Measured on one 30 fps / 321-frame / 10.70 s clip: following the source gives 308 frames / 10.27 s / 30 fps, forcing 24 gives 247 frames / 10.29 s / 24 fps — same duration, no slowdown.

## License

MIT. The Tela engine is [sfumato-ai/tela](https://github.com/sfumato-ai/tela), the node wrapper is [MieMieeeee/ComfyUI-Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela); their licenses apply to their parts.
