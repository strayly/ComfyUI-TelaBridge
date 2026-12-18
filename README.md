# ComfyUI-TelaBridge

用 Tela 引擎（MiniMax H3 Ref2VA）给两段视频补中间段，或者只给一段让它往后延长。

🌏 [简体中文](README.md) | [English](README_en.md)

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

## 六个节点

都在 `MiniMax H3 / TelaBridge` 分类下，不依赖 ComfyUI-H3Bridge，装这一个包就够。

| 节点 | 干什么 |
|---|---|
| **Tela 段参数** `TelaSegSize` | 横竖屏 + 百万像素 + 秒数 → 宽 / 高 / 中间段帧数 / 段参数包。宽高帧数只填这一处 |
| **Tela 桥接·双钉** `TelaBridgePins` | 读 A 尾 / B 头，按帧号钉成 Frame Pins；没有 B 时自动进延长模式 |
| **Tela 桥接·长视频按秒切** `TelaBridgeSplit` | 手上有整条长片时，按秒挖掉一块当空洞，切出前段 / 后段 |
| **Tela 桥接·拼接成片** `TelaConcat` | 掐掉中间段重复的头尾帧，拼成一条，跑完节点上直接播 |
| **Tela 桥接·存视频并播放** `TelaSaveVideo` | IMAGE(+AUDIO) → mp4，长片走 rawvideo 管道，比逐帧存图快得多 |
| **Tela 桥接·角色包** `TelaActorPack` | 把 refmod 的分片目录（`p1..p8.safetensors`）合成单个 Persona Pack |

参数只填一处：宽、高、中间段帧数、空洞秒数，全从「段参数」那一根线带过来。三个视频口都是 `LoadVideo` 文件选择框，不用手打路径。

---

## 两种玩法

### 一、补中间段

```
段参数 ─┬─ 宽/高/帧数 → 空 latent
        └─ 段参数包 ──→ 双钉
LoadVideo(前段) ─────→ 双钉 ─┬─ frame_pins → Ref2VA References → 采样
LoadVideo(后段) ─────→ 双钉 ─┴─ 桥接包 ─────→ 拼接 → 成片
```

手上有整条长片、想把某一段重做，就把「长视频按秒切」接进双钉的 `分割包`，两个 LoadVideo 那两根线可以断掉：

```
LoadVideo(长视频) → 长视频按秒切 ─ 分割包 ─→ 双钉
```

空洞多长不用填——直接吃段参数上的「中间段有效时长秒」。

### 二、只有前段，往后延长

后段视频空着不接，节点自己进延长模式：只钉 A 末尾 n 帧，**尾部什么都不锁**，模型从 A 的最后一个动作往下长。生成段只掐开头 n 帧，剩下整段接在 A 后面。

<p align="center">
  <img src="docs/extend_prompt_scene.jpg" width="900">
</p>

⚠️ **延长模式下 prompt 必须写 A 所在的场景。** 上图是同一个 A（青砖巷子）：上排 prompt 写成了海边栈道，延长出来的 4 秒整段跳到海边、人还骑着车；下排 prompt 写的巷子，续出来的才是同一条巷子里走到木门前回头。钉帧只保证第一帧对得上，场景全靠 prompt。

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

`workflows/` 下三个，拖进 ComfyUI 即可：

| 文件 | 节点 | 用途 |
|---|---|---|
| `bridge_two_clips.json` | 13 | 双钉补中间段。接分割包＝长视频按秒挖洞，断掉＝两个现成文件衔接 |
| `extend_single_clip.json` | 10 | 只有一个前段，往后续写 |
| `longform_window.json` | 8 | 分窗模式出一条长片，一条 prompt 从头走到尾 |

示例里视频口接的是 `LoadVideo`，把片子丢进 `ComfyUI/input/` 就能在下拉里选到。

---

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| 每边钉帧数 | 5 | 5 = 多帧钉。填 1 自动改走首尾帧锁（First/Last Frame），不走 pins。0 = 跟段参数上的引导帧数 |
| 中间段有效时长秒 | 4.0 | 成片里这段实际占几秒。生成帧数会吸附到 17k+5（5/22/39…） |
| 后段取帧起点 | 0 | B 从第几帧开始当尾巴，一般不用动 |
| 中间段起点秒 | 6.0 | 长视频模式下空洞从第几秒开始；前段就从 0 秒到这儿 |
| 只演练 | false | 只报帧号不切文件，先确认切点 |
| 成片帧率 | 0 | 0 = 跟源片帧率（源 30 就出 30、源 24 就出 24、源 10 就出 10）。只有填了数才强制，填的和源不一致时 A/B 自动转成这个帧率 |
| 帧率（TelaSaveVideo） | 0 | 分窗模式下单独存片用。0 = 按生成段原生帧率原样存（Tela 出片 24fps），填 30/60 = 存的时候补到该帧率 |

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
- **帧率一律跟源，不转 24。** 源 30fps 就按 30fps 切 A/B、成片 30fps；源 24 就 24；源 10 就 10。整个链路里没有「把源转成 24fps」这一步。Tela 模型本身固定出 24fps 画面，成片需要更高帧率时由拼接环节补到源帧率（运动插值，不是复制帧）。只有手填的「成片帧率」和源不一致时才转成手填值。实测：30fps / 321 帧 / 10.70 秒的素材，A 90 帧 + B 97 帧原样切、成片 308 帧 / 10.27 秒 / 30fps；另造一条 10fps 的短片，A 10 帧 + B 10 帧、成片 10fps。

## 许可

MIT。Tela 引擎本身见 [sfumato-ai/tela](https://github.com/sfumato-ai/tela)，节点封装见 [MieMieeeee/ComfyUI-Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela)，各自的许可各自遵守。
