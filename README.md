# ComfyUI-TelaBridge

用 Tela 引擎（MiniMax H3 Ref2VA）给两段视频补中间段，或者只给一段让它往后延长。

🌏 [简体中文](README.md) | [English](README_en.md)

> **v2.0.0：界面全英文。** 节点标题、输入 / 输出名统一改成英文（ComfyUI-Manager 收录要求，多语言走官方 `locales/` 机制）。ComfyUI 语言设成中文时，界面仍显示中文（翻译在 `locales/zh/nodeDefs.json`）。
>
> 旧工作流打开后**连线不会断，但控件值可能被重置成默认值**，请按新参数名重设一次；示例工作流已同步更新。

---

## 为什么需要它

补中间段的常规做法是首尾帧：给模型两帧图，让它自己猜中间怎么动。动作一长就猜崩——两条腿原地反复抬、人绕到自行车后面去。

Tela 的 Ref2VA 支持 **Frame Pins**：直接告诉它"生成段的第 0 帧、第 1 帧……第 96 帧分别该长什么样"，帧号任填、帧数任意。TelaBridge 就是把这个能力接到两条现成视频上：

- 从 A 的**末尾**取 n 帧，钉在生成段的开头 `0..n-1`
- 从 B 的**开头**取 n 帧，钉在生成段的结尾 `total-n..total-1`
- 生成完掐掉这些重复帧，A + 新内容 + B 拼成一条

结果是一镜到底、没有硬切、没有跳帧。

<p align="center">
  <img src="docs/pins5_vs_lock1.jpg" width="900">
</p>

上排是每边钉 5 帧，走→扶把→抬腿跨过车架→坐上→起步，动作走完。下排是每边 1 帧（退化成首尾帧锁），腿抬到半空就不动了——同一对素材、同一个种子。

---

## 节点

都在 `MiniMax H3 / TelaBridge` 分类下，不依赖 ComfyUI-H3Bridge，装这一个包就够。

### 两个整合节点（新工作流用这两个）

| 节点 | 干什么 |
|---|---|
| **TelaBridge Long Segment** `TelaBridgeLongSegment` | 一条长视频：开始时间秒 / 结束时间秒 / 重新生成时长 / 引导帧数 / 帧率全在一个节点。按切点切出 A/B 后直接出 frame_pins、桥接包、首尾帧，下游只挂 latent / 参考集 / 拼接 |
| **TelaBridge Two Clip** `TelaBridgeTwoClip` | 前后两段现成视频：前段倒数秒（舍弃末尾几秒，默认 0）、后段起始秒（舍弃开头几秒，默认 0）定位钉帧窗口，加时长 / 引导帧 / 帧率。后段留空 = 单段延长 |

**长视频模式参数**
- `start_seconds` / `end_seconds`（开始 / 结束时间秒）：在整条长片上圈出要重做的那段。
- `regen_seconds`（重新生成时长秒）：填 0（默认）= 空洞长度 = 结束−开始；填正数就用这个时长，结束秒填 0 即可（结束点自动 = 开始+时长）。
- `guide_frames`（引导帧数）：每边钉几帧；1 = 首尾帧锁，≥2 = 多帧钉。
- `output_fps`（成片帧率）：0 = 跟源片帧率。

**两段模式参数**
- `front_trim_seconds`（前段倒数秒）：舍弃前段末尾几秒（0 = 不舍弃）。例如前段 20 秒填 2，最后 2 秒不进成片，从第 18 秒处的尾帧续接新段。
- `back_skip_seconds`（后段起始秒）：舍弃后段开头几秒（0 = 不舍弃）。填 2 = 跳过后段前 2 秒，从第 2 秒处起钉并接进成片。
- `regen_seconds`（重新生成时长秒）：两段模式必须填正数。

### 旧节点（老工作流兼容保留）

| 节点 | 干什么 |
|---|---|
| **TelaBridge Segment Size** `TelaSegSize` | 时长秒 + 引导帧数 → 宽 / 高 / 中间段帧数 / 段参数包。宽高自动跟源视频 |
| **TelaBridge Pins** `TelaBridgePins` | 读 A 尾 / B 头，按帧号钉成 Frame Pins；没有 B 时自动进延长模式 |
| **TelaBridge Split** `TelaBridgeSplit` | 手上有整条长片时，按秒挖掉一块当空洞，切出前段 / 后段 |
| **TelaBridge Concat** `TelaConcat` | 掐掉中间段重复的头尾帧，拼成一条，跑完节点上直接播 |
| **TelaBridge Save Video** `TelaSaveVideo` | IMAGE(+AUDIO) → mp4，长片走 rawvideo 管道，比逐帧存图快得多 |
| **TelaBridge Actor Pack** `TelaActorPack` | 把 refmod 的分片目录（`p1..p8.safetensors`）合成单个 Persona Pack |

参数只填一处：宽、高、中间段帧数、空洞秒数，全从「段参数」那一根线带过来。三个视频口都是 `LoadVideo` 文件选择框，不用手打路径。

> **宽高自动跟源视频**：段参数节点的「源视频」口接上一段/前段素材后，宽高直接读素材原生尺寸（吸附到 32 的倍数），不用再选横竖屏或填百万像素；不接才兜底 544×960。拼接成片的画布也以第一段素材的原生宽高为准，三段都等比缩放补黑边，不硬拉伸。
>
> **左上角的 A / MID / B 黄字不是水印**：那是「生成分段演示」开关打开后另存的 `_分段演示.mp4` 调试标记，用来对位三段接缝；干净成片 `bridge_*.mp4` 上没有这个字。不需要演示标记就把拼接节点的「生成分段演示」关掉。
>
> **出现上下/左右黑边或画面压扁**：先查段参数节点的说明行，看宽高是不是源素材的原生尺寸；源素材没接到「源视频」口时会兜底 544×960，和宽屏/偏方的素材对不上就会补黑边。
>
> **视频只走 LoadVideo 线**：整合节点上不再留文件下拉，长视频 / 前段 / 后段素材都由独立 `LoadVideo` 上传/预览节点拖线接进来；没接线会直接报错提示接哪根线。
>
> **分段音频（拼接节点 `TelaConcat`）**：
> - **前后段音频**：A、B 两段沿用各自原片音轨，或整体静音。
> - **中间段音频**（新生成的那段）：
>   - **模型生成音频（对口型）**（默认）：用采样器输出的 AUDIO，人声和中间段新口型对齐；
>   - **静音**：中间段不出声；
>   - **沿用原片音频**：长视频挖洞模式从源片挖洞时间窗截音轨；两段衔接模式取 A 尾 1 秒 + B 头 1 秒淡接铺满。背景音可用，但人声不会和新口型对齐。
> - 注意：人声和背景音在原片里混在同一条音轨，节点内不做分离；想换背景音又保留人声，需要先在外部做人声分离（UVR / Demucs）再分别铺。
> - 三段音轨在分段阶段统一重采样到 48kHz 立体声再进 concat：源片可能是 32k/44.1k，静音轨是 48k，混装会让后段音轨整体错位（实测 B 段语音晚约 1.2 秒）。

---

## 两种玩法

### 一、长视频挖洞（重做中间一段）

```
LoadVideo(长视频) → 整合·长视频挖洞 ─┬─ 宽/高/帧数 → 空 latent
                                    ├─ frame_pins + 首/尾帧 → Ref2VA References → 采样
                                    └─ 桥接包 ─→ 拼接 → 成片
```

整条长片上圈出要重做的那段：开始/结束秒定切点，时长填 0 就按结束−开始算。

### 二、前后两段衔接（或单段延长）

```
LoadVideo(前段) ─→ 整合·前后两段衔接 ─┬─ 宽/高/帧数 → 空 latent
LoadVideo(后段) ─↘                  ├─ frame_pins + 首/尾帧 → References → 采样
                                     └─ 桥接包 ─→ 拼接 → 成片
```

后段视频留空就是延长模式：只钉 A 末尾 n 帧，**尾部什么都不锁**，模型从 A 的最后一个动作往下长。

⚠️ **延长模式下 prompt 必须写 A 所在的场景。** 同一个 A（青砖巷子）：prompt 写成海边栈道，延长出来的 4 秒整段跳到海边、人还骑着车；prompt 写巷子，续出来的才是同一条巷子里走到木门前回头。钉帧只保证第一帧对得上，场景全靠 prompt。

---

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/strayly/ComfyUI-TelaBridge.git
```

重启 ComfyUI。刷新工作流面板（侧栏那个刷新按钮），搜 `Tela` 就能看到三个示例。

前置条件：

1. **ComfyUI** 较新版本（用到 `comfy_api.input_impl.VideoFromFile`）
2. **[ComfyUI-Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela)** —— 提供 `MieTelaRef2VASamplerV2` / `MieTelaRef2VAReferences` / `MieTelaH3Models`，以及 Frame Pins 类型
3. **ffmpeg / ffprobe** 放进 PATH（或放在 `C:\ffmpeg\bin`）。Windows 版可直接下 [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) 的 essentials
4. **Tela 引擎 + MiniMax H3 权重**：见 Mie-Tela 的说明。本包实测用的是 `minimax_h3_ref2va_pruned_int8_convrot` + `minimax_h3_video_vae_int8_convrot`（**不能**用 `_fp16`，会报 dtype 不匹配）+ `minimax_h3_audio_vae_fp32`

---

## 工作流示例

`workflows/` 下两个，拖进 ComfyUI 即可：

| 文件 | 用途 |
|---|---|
| `bridge_dual_mode.json` | 一个文件里两条管线：左「长视频挖洞」、右「前后两段衔接」。模型和提示词共享，latent / 参考集 / 采样 / 拼接各一条；默认静音左侧长视频管线，要用哪条就整组取消静音，别两条采样同时跑（16G 显存） |
| `longform_window.json` | 分窗模式出一条长片，一条 prompt 从头走到尾 |

示例里视频口接的是独立 `LoadVideo` 上传/预览节点；素材只通过视频线进入整合节点，节点本身不再提供文件下拉。

---

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `pins_per_side`（每边钉帧数） | 5 | 5 = 多帧钉。填 1 自动改走首尾帧锁（First/Last Frame），不走 pins。0 = 跟段参数上的引导帧数 |
| `segment_seconds`（中间段有效时长秒） | 4.0 | 成片里这段实际占几秒。生成帧数会吸附到 17k+5（5/22/39…） |
| `back_start_frame`（后段取帧起点） | 0 | B 从第几帧开始当尾巴，一般不用动 |
| `start_seconds`（中间段起点秒） | 6.0 | 长视频模式下空洞从第几秒开始；前段就从 0 秒到这儿 |
| `dry_run`（只演练） | false | 只报帧号不切文件，先确认切点 |
| `output_fps`（成片帧率） | 0 | 0 = 跟源片帧率（源 30 就出 30、源 24 就出 24、源 10 就出 10）。只有填了数才强制，填的和源不一致时 A/B 自动转成这个帧率 |
| `fps`（TelaSaveVideo 的帧率） | 0 | 分窗模式下单独存片用。0 = 按生成段原生帧率原样存（Tela 出片 24fps），填 30/60 = 存的时候补到该帧率 |

### 每边钉几帧：5 还是 1

同一对素材、同样 4 秒空洞、544×960、6 步 `pika_6`、RTX 5060 Ti 16G：

| | 探针耗时 | DiT | 成片 | 动作 |
|---|---|---|---|---|
| 每边 5 帧 | 181.0 s | 167.9 s | 591 帧 / 24.69 s | 动作完整走完 |
| 每边 1 帧 | 111.7 s | 95.9 s | 600 帧 / 25.02 s | 快 38%，但动作卡在抬腿 |

要动作就 5 帧，赶时间才用 1 帧。这个对比就是上面第一张图。

另外测过每边 22 帧：702 秒（4.3 倍耗时），接缝更稳但动作一样夸张，不划算。

---

## 实测数据

- 分窗模式：294 帧 / 12.25 秒，模型侧 193 秒，≈15.8 秒/输出秒
- 延长模式：12 秒前段 + 4 秒续写 = 16.2 秒成片
- 拼接全部走 ffmpeg 的 rawvideo 管道 + concat，没有逐帧 PNG 落盘的漫长等待

<p align="center">
  <img src="docs/window_drift.jpg" width="900">
</p>

分窗那条长片的跨窗抽帧。第 5、6 帧背景里冒出城市建筑又消失——长镜头 prompt 里别安排"转头看别处"这种动作，模型会顺着视线补出不存在的场景。

---

## 已知限制

- **延长模式尾部无锚会漂。** 4 秒内还行，10 秒以上墙面纹理、光线会慢慢飘。要长就切一段 B 用桥接，或者分段续写、每段从上一段尾帧重新钉。
- **1 帧锁动作容易卡住。** 只有首尾两张图时，模型不知道中间怎么动。
- **`persona_pack` 连不上线。** Mie-Tela 那个输入是 socketless widget，只能手填路径；`TelaActorPack` 输出的路径得手动复制进去。
- **Frame Pins 和 First/Last Frame 互斥。** 同一帧既被锁又被钉，Mie-Tela 的 `validate_frame_pins` 会拦。
- 生成段帧数吸附 17k+5，所以「4.0 秒」实际可能是 107 帧（4.46 秒），不是正好 96。
- **帧率一律跟源，不转 24。** 源 30fps 就按 30fps 切 A/B、成片 30fps；源 24 就 24；源 10 就 10。整个链路里没有「把源转成 24fps」这一步。Tela 模型本身固定出 24fps 画面，成片需要更高帧率时由拼接环节补到源帧率（运动插值，不是复制帧）。只有手填的「成片帧率」和源不一致时才转成手填值。两段帧率不一致时，成片以前段帧率为准，后段在拼接时重采样到该帧率；舍弃秒数按各段自己的帧率换算帧数。中间段帧数按引擎 24fps 计时，A/B 帧↔秒按各自源帧率算。实测：30fps / 321 帧 / 10.70 秒的素材，A 90 帧 + B 97 帧原样切、成片 308 帧 / 10.27 秒 / 30fps；另造一条 10fps 的短片，A 10 帧 + B 10 帧、成片 10fps；混合 30fps(A)+25fps(B) 时 A 丢 2 秒=60 帧、B 丢 1 秒=25 帧，成片输出 30fps。

## 许可

MIT。Tela 引擎本身见 [sfumato-ai/tela](https://github.com/sfumato-ai/tela)，节点封装见 [MieMieeeee/ComfyUI-Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela)，各自的许可各自遵守。
