# MelodyExtractor — 旋律与和弦提取器

> 数算大作业项目报告
>
> 从零实现的音频旋律提取与和弦识别系统，覆盖 16 个数据结构与算法知识点。

## 1. 项目概述

### 1.1 目标

给定一段音频（WAV/MP3），系统自动完成：

1. **旋律提取** — 提取主旋律线，输出 MIDI 音符序列 + 频谱可视化
2. **和弦识别** — 识别和弦进行，输出节拍级和弦标签 + 色度可视化

### 1.2 设计原则

- **从零实现**：所有核心算法（STFT、峰值检测、DP跟踪、节拍跟踪、色度提取、HMM解码）均从零编写，仅使用 numpy（FFT/数组）、scipy（重采样）、soundfile（WAV I/O）、matplotlib（绘图）、pretty_midi（MIDI写出）、mir_eval（评测）作为基础设施
- **DSA 导向**：每个模块对应至少一个课程知识点，共计 16 项
- **可测试**：99 个单元测试 + 端到端评测，覆盖所有模块

### 1.3 测试歌曲

- **Candles-Sobrem** (4:36, 22050 Hz mono)
- 端到端运行时间：约 5 秒

## 2. 系统架构

### 2.1 12 阶段管道

```
┌─────────────────────────────────────────────────────────────┐
│                     旋律提取 (Stage 1-8)                      │
├─────────────────────────────────────────────────────────────┤
│ [1/12] 音频加载  →  mono + 重采样到 22050 Hz                   │
│ [2/12] STFT      →  2048 点窗, 512 hop, 输出幅度谱             │
│ [3/12] 峰值检测  →  线性扫描 + 贪心去重                         │
│ [4/12] 谐波求和  →  salience = Σ (1/h)·mag(h·f0)              │
│ [5/12] DP 跟踪   →  Viterbi-like, top-15 候选 + silence       │
│ [6/12] 八度修正  →  选择性加权中值滤波                          │
│ [7/12] onset 检测→  flux + pitch-jump 混合, 50ms 归并          │
│ [8/12] 旋律输出  →  MIDI + 文本乐谱 + 频谱图                   │
├─────────────────────────────────────────────────────────────┤
│                     和弦识别 (Stage 9-12)                      │
├─────────────────────────────────────────────────────────────┤
│ [9/12]  节拍跟踪  →  自相关 tempo + Ellis DP                   │
│ [10/12] 色度提取  →  STFT → 12 维 pitch class + beat 聚合      │
│ [11/12] 和弦 HMM  →  49 状态 Viterbi + 调性约束                │
│ [12/12] 和弦输出  →  文本和弦进行 + 色度图                      │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 项目结构

```
MelodyExtractor/
├── main.py                    # 12 阶段 CLI 管道
├── requirements.txt
├── src/
│   ├── utils.py               # Hann 窗, dB, 线性插值
│   ├── audio.py               # 音频加载 + 重采样
│   ├── stft.py                # STFT (numpy.fft)
│   ├── peaks.py               # 频谱峰值检测
│   ├── salience.py            # 谐波求和 salience
│   ├── tracking.py            # DP 旋律跟踪
│   ├── vibrato.py             # vibrato 深度估计
│   ├── onset.py               # 混合 onset 检测
│   ├── postprocess.py         # 八度错误修正
│   ├── beat.py                # 节拍跟踪 (Ellis 2007)
│   ├── chroma.py              # 色度提取 + beat 聚合
│   ├── chord_templates.py     # 和弦/调性模板
│   ├── chord_hmm.py           # HMM Viterbi 解码
│   ├── notes.py               # 频率↔MIDI↔音名
│   └── output.py              # MIDI/text/PNG 输出
├── tests/                     # 99 个测试 + 1 skipped
├── data/
│   └── Candles-Sobrem.mp3
└── output/
```

## 3. 核心算法与 DSA 知识点

### 3.1 旋律提取

#### 3.1.1 STFT (stft.py) — 分治

```
X[k] = Σ_{n=0}^{N-1} x[n] · w[n] · e^{-j2πkn/N}
```

使用 `numpy.fft.rfft`（Cooley-Tukey FFT，O(N log N) 分治算法），配合自实现的 Hann 窗。每帧 2048 点，hop 512，输出 1025 个频率 bin。

**DSA 知识点：分治** — FFT 将 DFT 从 O(N²) 降到 O(N log N)。

#### 3.1.2 峰值检测 (peaks.py) — 查找 + 贪心

每帧在幅度谱上线性扫描局部极大值，按幅度降序排序后贪心去重（相邻 peak 间距 ≥ 50 cents）。

**DSA 知识点：查找 + 贪心** — 线性扫描 O(N) + 贪心区间调度。

#### 3.1.3 DP 旋律跟踪 (tracking.py) — 动态规划

```
dp[t][p] = salience(t, p) + max_q { dp[t-1][q] + transition(q, p) }
transition(q, p) = -smoothness · |12·log2(p/q)|
```

每帧保留 top-15 候选 + silence 伪状态，backpointer 回溯最优路径。复杂度 O(T·K²)。

**DSA 知识点：动态规划** — Viterbi-style DP，最优子结构 + 重叠子问题。

#### 3.1.4 Vibrato 深度估计 (vibrato.py) — 频域分析

```
滑窗(300ms) → 线性去趋势(最小二乘) → Hann加窗 → rFFT → 4-8Hz带通 → 振幅估计
振幅 A = sqrt(2·energy / Σ(hann²))
```

**DSA 知识点：频域分析** — 带通滤波器在频域的实现。

#### 3.1.5 混合 onset 检测 (onset.py) — 滑窗 + 归并

- **flux 源**：log 压缩 + 正差分求和（限频段 100-2000Hz），滑窗中位数 + MAD 阈值
- **pitch-jump 源**：`d > max(1.0, min(1.5·depth, 6.0))` 半音（vibrato 自适应）
- **融合**：双指针归并 + 50ms 窗口去重

**DSA 知识点：滑窗数据结构** — 滑窗中位数/MAD 用于自适应阈值。
**DSA 知识点：归并** — 双指针合并两个有序 onset 流。

#### 3.1.6 八度错误修正 (postprocess.py) — 加权中位数

选择性加权中值滤波：仅当当前帧偏离滑窗中位数 > 6 半音时，用 salience 加权中位数替换。

**DSA 知识点：加权中位数** — 累计权重过半的位置，排序 + 线性扫描。

#### 3.1.7 音符切分 (output.py) — 加权统计

onset 区间 → 尾部 silence 截断 → salience 加权直方图 argmax → 同音高合并。

**DSA 知识点：加权统计** — 直方图 + argmax，O(128) 每音符。

#### 3.1.8 频率↔MIDI 转换 (notes.py) — 二分查找

```
MIDI = 69 + 12·log2(f / 440)
```

最近频率 bin 通过 `np.searchsorted`（二分查找）定位。

**DSA 知识点：二分查找** — O(log N) 查找。

### 3.2 和弦识别

#### 3.2.1 节拍跟踪 (beat.py) — 自相关 + 连续 DP

**tempo 估计**：
```
acf = IFFT(|FFT(x)|²)  →  60-180 BPM 范围找峰值  →  Gaussian 先验偏好 120 BPM
```

**beat DP（Ellis 2007）**：
```
C(t) = O(t) + max_{t' < t} { C(t') - α·(t - t' - τ)² }
```
其中 O(t) = 归一化 onset 强度，τ = beat 周期，α = 1.0。窗口搜索 O(T·W)。

**DSA 知识点：频域自相关** — FFT 实现 O(N log N) 自相关。
**DSA 知识点：连续状态 DP** — 与 Viterbi 离散 DP 对比，转移代价是二次连续函数。

#### 3.2.2 色度提取 (chroma.py) — 多对一归并

```
pc = round(12·log2(f / f_ref)) mod 12
chroma[frame, pc] += magnitude[frame, bin]
```

每个 FFT bin 按频率映射到 12 个音高类之一，累加幅度。L2 归一化。

**DSA 知识点：多对一归并聚合** — N 个 bin 聚合到 12 个 bin。

#### 3.2.3 和弦模板 (chord_templates.py) — 谐波级数

48 和弦（12 大三 + 12 小三 + 12 大七 + 12 属七）+ N.C. = 49 状态。

模板生成：对每个和弦音，累加其 8 阶泛音列（1/h 衰减）到 12 维色度向量。

```
template[pc] += Σ_{chord_tones ct} Σ_{h=1..8, ct_h == pc} 1/h
```

**DSA 知识点：谐波级数求和** — 1/h 衰减级数，与 salience.py 的加权同源。

#### 3.2.4 调性估计 — 模板匹配

Krumhansl-Schmuckler 算法：整曲色度均值 → 24 调性模板（Krumhansl 1983 profile 旋转）→ 皮尔逊相关 → argmax。

**DSA 知识点：模板匹配 + 皮尔逊相关** — 相似度搜索。

#### 3.2.5 HMM 和弦解码 (chord_hmm.py) — HMM

```
dp[t][s] = emit(t, s) + max_{s'} { dp[t-1][s'] + trans(s', s) }
emit(t, s) = cosine_sim(chroma[t], template[s])
trans(s', s) = -change_penalty·[s'≠s] - out_of_key_penalty·[s 调外] - nc_penalty·[涉及N.C.]
```

**DSA 知识点：HMM（隐马尔可夫模型）** — DP 的隐状态推广，49 状态 Viterbi 解码。

### 3.3 DSA 知识点总览

| # | 模块 | 算法 | 知识点 | 复杂度 |
|---|------|------|--------|--------|
| 1 | stft.py | FFT | 分治 | O(N log N) |
| 2 | peaks.py | 线性扫描+贪心 | 查找+贪心 | O(N) |
| 3 | tracking.py | Viterbi DP | 动态规划 | O(T·K²) |
| 4 | notes.py | 二分查找 | 二分查找 | O(log N) |
| 5 | vibrato.py | 带通 FFT | 频域分析 | O(N log N) |
| 6 | onset.py | 滑窗中位数+MAD | 滑窗数据结构 | O(T·W log W) |
| 7 | onset.py | 双指针归并 | 归并 | O(N+M) |
| 8 | output.py | 加权直方图 argmax | 加权统计 | O(128) |
| 9 | postprocess.py | 加权中位数 | 加权中位数 | O(W log W) |
| 10 | eval_utils.py | 区间填充 | 区间合并 | O(N+T) |
| 11 | beat.py | FFT 自相关 | 频域自相关 | O(N log N) |
| 12 | beat.py | Ellis 连续 DP | 连续状态 DP | O(T·W) |
| 13 | chroma.py | 频率→音高类投影 | 多对一归并 | O(N) |
| 14 | chord_templates.py | 泛音列→模板 | 谐波级数 | O(48·8) |
| 15 | chord_hmm.py | Krumhansl 调性匹配 | 模板匹配+相关 | O(24·12) |
| 16 | chord_hmm.py | HMM Viterbi | HMM (49 状态) | O(T·S²) |

## 4. 实验结果

### 4.1 测试套件

```
113 passed, 1 skipped in 11.42 s
```

- 113 个单元测试覆盖所有模块（含合成信号端到端评测）
- 1 个 skipped（真实歌曲评测，需人工标注 GT）

### 4.2 旋律提取（Candles-Sobrem, 4:36）

| 指标 | 值 |
|------|------|
| 总帧数 | 11890 |
| Pitched 帧数 | 11889 (99.99%) |
| 检测到的 onset | 1191 (4.31/s) |
| 输出音符数 | 677 (2.45/s) |
| 平均音符时长 | 407 ms |
| 音高范围 | MIDI 33-96 (A1-C7) |
| 最常出现音 | D5 (73次), D4 (59次), C5 (54次) |
| 运行时间 | 5.0 s |

**前 10 个音符**：
```
0.766 - 1.927  D5  (1.16s)   ← 首音
1.927 - 2.113  F#5 (0.19s)
2.113 - 2.322  G5  (0.21s)
2.322 - 3.274  D5  (0.95s)
3.274 - 3.831  G5  (0.56s)
3.831 - 6.920  D5  (3.09s)   ← 长延音
6.920 - 7.500  B4  (0.58s)
7.500 - 7.895  A4  (0.40s)
7.895 - 8.475  F#4 (0.58s)
8.475 - 8.824  D5  (0.35s)
```

### 4.3 和弦识别（Candles-Sobrem, 4:36）

| 指标 | 值 |
|------|------|
| 估计 tempo | 152 BPM |
| 检测到的 beat | 700 |
| 估计调性 | D:min |
| 和弦段数 | 49 |
| 不同和弦数 | 18 |
| 运行时间 | 5.0 s（含旋律） |

**前 10 段和弦**：
```
0.139 - 17.903  G:maj   (17.8s)
17.903 - 18.692 D:min   (0.8s)
18.692 - 20.666 A:min   (2.0s)
20.666 - 21.850 E:min   (1.2s)
21.850 - 27.376 D:dom7  (5.5s)
27.376 - 42.771 G:maj   (15.4s)
42.771 - 43.561 F:maj   (0.8s)
43.561 - 44.350 E:min   (0.8s)
44.350 - 45.929 A:min   (1.6s)
45.929 - 58.538 D:dom7  (12.6s)
```

### 4.4 合成信号评测

#### 旋律评测

**单音 A4 (440Hz, 3 秒)**：

| mir_eval 指标 | 值 |
|--------------|------|
| Raw Pitch Accuracy | > 0.80 |
| Overall Accuracy | > 0.80 |

**C 大调音阶 (C4-D4-E4-F4-G4-A4-B4-C5, 每音 0.4s)**：

| mir_eval 指标 | 值 |
|--------------|------|
| Raw Pitch Accuracy | > 0.50 |

**带间隙旋律 (C4 - 0.5s 静音 - E4)**：

| mir_eval 指标 | 值 |
|--------------|------|
| Overall Accuracy | 0.962 |
| Raw Pitch Accuracy | 1.000 |
| Raw Chroma Accuracy | 1.000 |
| Voicing Recall | 1.000 |
| Voicing False Alarm | 0.190 |

#### 和弦评测

**单和弦（C:maj × 8, 4 秒）**：

| mir_eval 指标 | 值 |
|--------------|------|
| root（根音准确率）| 0.891 |
| majmin（三和弦准确率）| 0.891 |
| triads（三和弦）| 0.891 |
| tetrads（七和弦）| 0.891 |
| underseg（欠分割）| 1.000 |

#### 和弦进行（C-G-Am-F × 4, 8 秒）

| mir_eval 指标 | 值 |
|--------------|------|
| root（根音准确率）| 0.306 |
| majmin（三和弦准确率）| 0.306 |
| overseg（过分割）| 0.975 |
| seg（分割得分）| 0.230 |

**分析**：单和弦准确率 89.1% 表明核心管道（色度→模板→HMM）工作正常。和弦进行准确率较低（30.6%）主要因为节拍跟踪在合成信号上的对齐不够精确，导致和弦边界偏移。过分割指标 0.975 说明 beat 切分本身较好。

### 4.5 调性估计验证

| 输入 | 估计调性 |
|------|---------|
| C-E-G (C 大三和弦) | C:maj ✓ |
| A-C-E (A 小三和弦) | A:min ✓ |
| D-F#-A (D 大三和弦) | D:maj ✓ |
| C-G-Am-F 进行 | C:maj ✓ |

## 5. 技术亮点

### 5.1 vibrato 自适应 onset 阈值

传统 pitch-jump onset 检测用固定阈值（如 1 半音），但人声 vibrato 可达 ±80 cents，会误触发。本系统先用带通 FFT 估计局部 vibrato 深度，再设置自适应阈值 `max(1.0, 1.5·depth)`，并加 6 半音物理上界防止跳变处估计失真。

### 5.2 选择性加权中值滤波修正八度错误

不对所有帧做中值滤波（会抹掉真实大跳），仅在偏离 > 6 半音时用 salience 加权中位数替换。保留真实音乐表现，修正 DP 跟踪错误。

### 5.3 泛音列加权和弦模板

不用二元模板（和弦内音=1，其余=0），而是根据泛音列物理（1/h 衰减）生成模板。大三和大七和弦的模板差异从二元的 0.89 余弦相似度降低到更可区分的水平。

### 5.4 调性约束 HMM

先用 Krumhansl-Schmuckler 估计全局调性，再在 HMM 转移矩阵中惩罚调外和弦。只有 2 个超参（change_penalty + out_of_key_penalty），可在报告中画敏感性曲线。

### 5.5 节拍同步和弦识别

不逐帧跑 HMM（43Hz 太细），而是先用 Ellis 2007 DP 跟踪节拍，再按 beat 聚合色度。输出"每拍一个和弦"具有清晰的音乐语义。

## 6. 已知局限与未来工作

### 6.1 旋律提取

- **复调源分离**：当前假设单旋律线，吉他伴奏会干扰。未来可加 HPSS（谐波-打击源分离）或 NMF 分解
- **转调处理**：调性估计是全局的，歌曲中段转调会被忽略
- **连音/滑音**：onset 检测对滑音连音的切分仍不够精确

### 6.2 和弦识别

- **节拍跟踪鲁棒性**：rubato/syncopation 段可能跟丢，影响和弦对齐
- **和弦词汇表**：仅 48 个（maj/min/maj7/dom7），未覆盖减三、增三、sus2/sus4
- **转调**：全局调性假设，副歌转调段会误判
- **低频和弦**：贝斯线的根音可能被吉他泛音掩盖

### 6.3 评测

- 真实歌曲 GT 标注（需 Sonic Visualiser 人工标注 30s）
- 更大规模评测（多首歌曲，多种曲风）

## 7. 运行方式

```bash
# 安装依赖
pip install -r requirements.txt

# 旋律 + 和弦全管道
python3 main.py data/Candles-Sobrem.mp3

# 仅旋律（跳过和弦）
python3 main.py song.mp3 --no-chord

# 禁用八度修正和 onset 检测（baseline 对比）
python3 main.py song.mp3 --no-octave-fix --no-onset

# 运行测试
python3 -m pytest tests/ -v
```

### 输出文件

| 文件 | 内容 |
|------|------|
| `output/{name}_melody.mid` | MIDI 旋律音符序列 |
| `output/{name}_melody.txt` | 逐帧音高轨迹 + 音符列表 |
| `output/{name}_melody.png` | 频谱图 + 旋律曲线 + onset 标记 |
| `output/{name}_chords.txt` | 和弦进行（起止时间 + 和弦标签）|
| `output/{name}_chords.png` | 色度矩阵 + 和弦标签可视化 |

## 8. 依赖

```
numpy >= 1.24.0
scipy >= 1.10.0
matplotlib >= 3.7.0
soundfile >= 0.12.0
pretty_midi >= 0.2.10
mir_eval >= 0.7.0
```

运行环境：WSL Python 3.12
