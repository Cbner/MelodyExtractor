# MelodyExtractor — 音频旋律与和弦提取

基于 **STFT + 动态规划** 的音频旋律提取，以及 **色度 + HMM** 的和弦识别。
从零实现全部核心算法，覆盖 16 个数据结构与算法知识点。

《数据结构与算法 B》课程大作业。

## 功能

给定一段音频（WAV/MP3），系统自动完成：

1. **旋律提取** — 主旋律音高序列 → MIDI + 文本乐谱 + 频谱可视化
2. **和弦识别** — 节拍级和弦标签 → 和弦进行 + 色度可视化
3. **干净扒谱** — 默认输出 `_score.txt`/`_score.mid` 单旋律谱面，以及 `_score_full.txt`/`_score_full.mid` 旋律+和弦标签谱面
4. **复音钢琴转写** — 从频谱直接估计多个同时发声的 MIDI 音符，输出 `_piano.mid`、`_piano_score.txt`、`_piano_roll.png`
5. **严格节奏量化** — 基于 beat tracking 将复音钢琴音符吸附到固定节奏网格，输出 `_piano_quantized.*`

## 算法管道

```
┌─────────────── 旋律提取 (Stage 1-8) ───────────────┐
│ audio → STFT → peaks → salience → DP tracking →     │
│ octave-fix → onset detection → melody output        │
├─────────────── 和弦识别 (Stage 9-12) ──────────────┤
│ beat tracking → chroma → chord HMM → chord output   │
├─────────────── 复音钢琴转写 ───────────────────────┤
│ STFT → MIDI pitch activation → note runs → RH/LH MIDI│
└─────────────────────────────────────────────────────┘
```

### 核心算法

| 模块 | 算法 | DSA 知识点 |
|------|------|-----------|
| stft.py | FFT | 分治 |
| peaks.py | 线性扫描 + 贪心 | 查找 + 贪心 |
| tracking.py | Viterbi-like DP | 动态规划 |
| notes.py | 闭式公式 + 二分查找 | 二分查找 |
| vibrato.py | 带通 FFT | 频域分析 |
| onset.py | 滑窗中位数 + MAD + 归并 | 滑窗 + 归并 |
| postprocess.py | 选择性加权中位数 | 加权中位数 |
| output.py | 加权直方图 argmax | 加权统计 |
| beat.py | FFT 自相关 + Ellis DP | 自相关 + 连续 DP |
| chroma.py | 频率→音高类投影 | 多对一归并 |
| chord_templates.py | 泛音列加权模板 | 谐波级数 |
| chord_hmm.py | Krumhansl 调性 + HMM Viterbi | 模板匹配 + HMM |

**共计 16 个 DSA 知识点**，详见 [REPORT.md](REPORT.md)。

## 项目结构

```
MelodyExtractor/
├── main.py                    # 12 阶段 CLI 管道
├── requirements.txt
├── REPORT.md                  # 项目报告
├── src/
│   ├── utils.py               # Hann 窗, dB, 线性插值
│   ├── audio.py               # 音频加载 + 重采样
│   ├── stft.py                # STFT (numpy.fft)
│   ├── peaks.py               # 频谱峰值检测
│   ├── salience.py            # 谐波求和 salience
│   ├── tracking.py            # DP 旋律跟踪 ⭐核心
│   ├── vibrato.py             # vibrato 深度估计
│   ├── onset.py               # 混合 onset 检测
│   ├── postprocess.py         # 八度错误修正
│   ├── beat.py                # 节拍跟踪 (Ellis 2007)
│   ├── chroma.py              # 色度提取 + beat 聚合
│   ├── chord_templates.py     # 和弦/调性模板
│   ├── chord_hmm.py           # HMM Viterbi 解码
│   ├── polyphonic.py          # 复音钢琴音符提取 + piano roll
│   ├── notes.py               # 频率↔MIDI↔音名
│   └── output.py              # MIDI/text/PNG 输出
├── docs/                      # 提交文档（PDF 报告等）
├── tests/                     # 113 个测试 + 1 skipped
├── LICENSE                    # MIT License
├── data/
│   └── Candles-Sobrem.mp3     # 测试歌曲 (4:36)
└── output/
```

## 运行

### 安装

```bash
pip install -r requirements.txt
```

### 使用

```bash
# 旋律 + 和弦 + 扒谱全管道
python3 main.py data/Candles-Sobrem.mp3

# 复音钢琴谱输出：生成 song_piano.mid / song_piano_roll.png / song_piano_score.txt
python3 main.py song.mp3 --no-chord

# 只输出主旋律扒谱（跳过和弦和图片，速度更快）
python3 main.py song.mp3 --no-chord --no-polyphonic --no-plot

# 仅旋律（跳过和弦识别）
python3 main.py song.mp3 --no-chord

# 手动限制扒谱音域，例如只保留 C4-C6
python3 main.py song.mp3 --melody-midi-min 60 --melody-midi-max 84

# 禁用八度修正和 onset 检测（baseline 对比）
python3 main.py song.mp3 --no-octave-fix --no-onset

# 调整 DP 平滑度
python3 main.py song.mp3 --smoothness 8.0 --top-k 20
```

### 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--sr` | 22050 | 目标采样率 (Hz) |
| `--window-size` | 2048 | STFT 窗口大小 |
| `--hop-size` | 512 | STFT 帧移 |
| `--top-k` | 15 | 每帧候选音高数 |
| `--smoothness` | 5.0 | DP 音高跳变惩罚 |
| `--octave-fix` / `--no-octave-fix` | on | 八度错误修正 |
| `--no-onset` | off | 跳过 onset 驱动的音符切分 |
| `--no-chord` | off | 跳过和弦识别 |
| `--transcribe` / `--no-transcribe` | on | 是否输出干净扒谱 |
| `--polyphonic` / `--no-polyphonic` | on | 是否输出复音钢琴转写 |
| `--melody-midi-min/max` | auto | 扒谱保留音域；默认从音频推断并偏向主旋律高声部 |
| `--poly-midi-min/max` | 36/96 | 复音钢琴转写音域 |
| `--max-polyphony` | 8 | 每帧最多保留的复音音符数 |
| `--poly-threshold` | 0.42 | 复音激活相对阈值，越高越保守 |
| `--quantize` / `--no-quantize` | on | 是否输出严格节奏量化版本 |
| `--quantize-subdivisions` | 4 | 每拍网格数；4 = 16 分音符，2 = 8 分音符 |
| `--min-note-duration` | 0.10 | 扒谱最短音符时值（秒） |
| `--no-midi` / `--no-text` / `--no-plot` | off | 跳过对应输出 |

### 输出文件

| 文件 | 内容 |
|------|------|
| `output/{name}_melody.mid` | MIDI 旋律音符序列 |
| `output/{name}_melody.txt` | 逐帧音高轨迹 + 音符列表 |
| `output/{name}_melody.png` | 频谱图 + 旋律曲线 + onset 标记 |
| `output/{name}_score.txt` | 清理后的扒谱音符表 |
| `output/{name}_score.mid` | 清理后的主旋律 MIDI |
| `output/{name}_score_full.txt` | 按小节整理的旋律 + 和弦标签谱面 |
| `output/{name}_score_full.mid` | 可播放的旋律 + 块状和弦标签 MIDI |
| `output/{name}_piano_score.txt` | 从频谱提取的复音钢琴左右手音符表 |
| `output/{name}_piano.mid` | 从频谱提取的复音钢琴 MIDI，含 Right Hand / Left Hand 两轨 |
| `output/{name}_piano_roll.png` | 复音钢琴卷帘图 |
| `output/{name}_piano_quantized_score.txt` | 严格节奏量化后的复音钢琴文本谱 |
| `output/{name}_piano_quantized.mid` | 严格节奏量化后的复音钢琴 MIDI |
| `output/{name}_piano_quantized_roll.png` | 严格节奏量化后的钢琴卷帘图 |
| `output/{name}_chords.txt` | 和弦进行（起止时间 + 和弦标签）|
| `output/{name}_chords.png` | 色度矩阵 + 和弦标签可视化 |

## 测试

```bash
python3 -m pytest tests/ -v
```

99 个单元测试 + 1 skipped（真实歌曲评测，需人工标注 GT）。

## 依赖

| 库 | 用途 |
|----|------|
| numpy | FFT, 数组运算 |
| scipy | 信号重采样 |
| matplotlib | 频谱图/色度图可视化 |
| soundfile | WAV 读写 |
| pretty_midi | MIDI 导出 |
| mir_eval | 旋律/和弦评测 |

**不使用** librosa、essentia 等高层音频分析库。所有核心算法从零实现。

## AI 使用声明

本项目在开发过程中使用了 Claude (Anthropic) 作为编程辅助工具。AI 辅助范围包括：架构设计、算法实现、测试用例生成和文档撰写。核心算法的原理理解和最终实现由作者与AI共同完成。

## License

本项目为课程作业，仅供学习参考。
