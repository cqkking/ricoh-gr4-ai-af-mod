# 理光 GR IV 硬件 DSP 主体识别对焦 (`CEVA-XM4`)

[English](README.md) | [简体中文](README_CN.md)

本项目是一个开源逆向研究与固件补丁项目，用于**唤醒理光 GR IV 机身内置的 CEVA-XM4 硬件 DSP**（Socionext Milbeaut M10V 平台），在**自动区域 AF** 下独立运行神经网络主体识别（人物、猫狗宠物与显著前景主体），配套开源重训的 INT16 权重模型，并已完整集成进 **GRMod 一键工具链**。

- **最新版本**：[`v1.3.1-dsp-p35-hardened`](https://github.com/cqkking/ricoh-gr4-ai-af-mod/releases/tag/v1.3.1-dsp-p35-hardened)（适配 GR IV **v1.21**）
- **上游 GRMod PR**：[`Maxwooow/Ricoh-GRMod#98`](https://github.com/Maxwooow/Ricoh-GRMod/pull/98)
- **版权合规说明**：本仓库与 Release **不包含任何理光/宾得官方版权二进制文件**，仅托管我们自训的开源 INT16 Blob 1 权重（`weights/`）与本地提取脚本；官方 K-3 Mark III v2.20 固件由用户在本地直接从理光官网下载并切片。

---

## 快速上手（最推荐）：在 GRMod 内一站式完成

1. 从 [`v1.3.1-dsp-p35-hardened`](https://github.com/cqkking/ricoh-gr4-ai-af-mod/releases/tag/v1.3.1-dsp-p35-hardened) 下载 **`GRMod_modern_dsp_af.exe`**（或基于 PR `#98` 自行构建）。
2. 在 GRMod 中打开官方 **GR IV v1.21** 固件，开启 **AI 主体识别 (硬件 DSP 加速)** 开关（与上方 CPU 版 AI 主体识别互斥）。
3. 开关下方会自动展开内置的 **3 文件生成器**：
   - 选择 **识别风格**：
     - **`人宠灵敏（推荐）`**（`v5_x3.0`）：人头、猫狗与主体召回率最高（默认推荐）
     - **`均衡稳健`**（`v5_x2.5`）：触发阈值更保守
     - **`宾得原厂`**（`stock`）：保留 K-3 III v2.20 原厂权重
   - 点击 **「一键下载并写入 3 个 DSP 文件」**（离线环境可点 **「从本地固件导入…」** 选择本地 `fwdc233b.bin`）。GRMod 会复用原生下载通道直连理光官网下载 K-3 Mark III v2.20（强校验 SHA-256），在本地切片并注入开源权重，逐文件校验 SHA-256。
   - **写入位置 — microSD 卡根目录（通过读卡器）**：请将 microSD 卡插入读卡器，将 `DF_EX.BIN`、`DF_ID_S.BIN`、`DF_IP.BIN` 写入根目录。*（实测 GR IV 通过 USB-C 连接电脑时走 MTP/PTP 协议，无法直接向机身内置存储或卡内写入 `.BIN` 文件。）*
4. 按常规流程导出并刷入打好补丁的 GR IV v1.21 固件即可。

### 命令行备选方式（零依赖 Python 3）

如果你习惯命令行本地生成 3 个 DSP 文件：

```bash
python3 tools/build_dsp_card.py /path/to/k3III_v220.zip --preset v5_x3.0 -o ./dsp_files
# 可选预设：v5_x3.0（默认）| v5_x2.5 | stock
```

通过读卡器将生成的 `DF_EX.BIN`（5,251,648 B）、`DF_ID_S.BIN`（65,536 B）、`DF_IP.BIN`（16,384 B）复制到 **microSD 卡根目录**。

---

## 相机端使用与 LiveView 状态角标

- **相机设置**：对焦模式设为 **自动区域 AF**，并打开 **人脸检测**（追踪 AF 与连续 AF 保持原厂行为，不劫持）。
- **LiveView 右上角极简状态角标**：
  - **`DSPAF`**（开机加载成功后显示约 4 秒自动隐藏）：DSP 固件与权重已正常就绪；
  - **`!DSP AF`**（常驻显示）：未在 microSD 卡根目录检测到 3 个 `.BIN` 文件（或连续推理超时 3 次以上）。运行时自动回退原厂 AF，并每约 5 秒检测热插拔卡恢复，无需拔电池。

---

## 核心架构与技术要点

| 模块 | 说明 |
| :--- | :--- |
| **硬件平台** | Socionext Milbeaut M10V + 片上 **CEVA-XM4 DSP**（与 Pentax K-3 Mark III 同族芯片，GR IV 原厂休眠未启用） |
| **内存池重定位** | 保留 `Pool[8] ImageAdjustWork` 原厂完整大小 **`0x01210000`（18.06 MB）**，迁至 `0x7ed00000..0x7ff10000`（从 `Heap[14] IMAGE1` 尾部切出，`551.375 MB` → `532.375 MB`，L1 MMU 属性完全一致 `0x14c26`）；`Pool[3] DspFw` 位于 `0x52100000`，`Pool[9] ModifiableAdjustWork`（`0x52810000..0x52930000`）完全未动 |
| **神经网络与权重** | 56×56 张量内 56×38 3:2 有效窗口（DSP 推理约 92–96 ms / ~10 FPS）；334,147 参数 INT16 Blob 1 U-Net（原始 668,416 B / gzip ~520 KB）经蒸馏与 QAT 重训 |
| **目标选择（Phase 3.5）** | 空间滞回粘性 + 置信度门控 1 帧快锁，优先锁定人头/猫狗与主体，兼顾显著前景 |
| **安全与可靠性** | 严格校验 `LoadDsp` 返回值 `lret == 1u`（失败清除 `[svc+4]` bit 1，支持 `C:` → `I:` 回退）、约 5 秒 SD 热插拔恢复、`DSPAF` / `!DSP AF` 角标（`x=458, w=78`）、`0xc7a4` 诊断块默认关闭；并包含 `StopDsp` 有界超时（`0x100000` 次轮询）与 `ChunkLoader` `DF_EX.BIN` 分块越界校验 |
| **自动化验证** | GR IV v1.21 真机实测通过（`d1210de`：插卡/拔卡/热插拔恢复、连拍/录像/多重曝光/长曝）；**12/12** Unicorn 测试、`npm run check` 与 `typecheck` 全部通过 |

完整技术分析、PR #98 评审修复与实测基准见 [`docs/PR98_Review_Fixes_and_Hardening_2026-12-30.md`](docs/PR98_Review_Fixes_and_Hardening_2026-12-30.md)、[`docs/Phase35_Benchmark_and_Release_Summary_2026-12-28.md`](docs/Phase35_Benchmark_and_Release_Summary_2026-12-28.md) 与 [`docs/GR4_CEVA_DSP_SubjectAF_Archive_2026-12-26.md`](docs/GR4_CEVA_DSP_SubjectAF_Archive_2026-12-26.md)。

---

## 仓库目录结构

```text
ricoh-gr4-ai-af-mod/
├── weights/                  # 开源重训 INT16 Blob 1 权重包 + manifest.json
│   ├── v5_x30_blob1.bin.gz   # 人宠灵敏（推荐）
│   ├── v5_x25_blob1.bin.gz   # 均衡稳健
│   └── manifest.json         # 三档识别风格的预期 SHA-256 校验表
├── tools/
│   ├── build_dsp_card.py     # 零依赖 Python 3 本地三文件生成器
│   ├── read_dsp_dump.py      # MakerNote 0xc7a4 无损热力图解析工具
│   ├── training/             # QAT / 知识蒸馏训练脚本与 INT16 权重编解码器
│   ├── eval/                 # 实拍场景与公开数据集评测脚本
│   └── re/                   # 固件容器、RTOS 与 Linux rootfs 逆向分析脚本
├── notebooks/                # Google Colab QAT 训练 Notebook
├── docs/                     # 技术总结、发布说明与早期阶段归档文档
│   ├── Phase35_Benchmark_and_Release_Summary_2026-12-28.md
│   ├── GR4_CEVA_DSP_SubjectAF_Archive_2026-12-26.md
│   ├── release-notes/        # v1.0.3 至 v1.3.0-dsp-p35-v5x3 各版本发布说明
│   └── archive/              # 历史 Step2C / Stage 3 调试记录
├── analysis/                 # 硬件 / RTOS / K-3 III 网络层映射 JSON 与审计报告
└── archive/                  # 早期 v1.20 独立补丁脚本、Step 1–2D 探针与旧版测试归档
```

---

## 版本演进

- **`v1.3.1-dsp-p35-hardened`（当前正式版 — GR IV v1.21，PR #98 `d1210de`）**：GR IV 真机实测通过；包含完整 18.06 MB `Pool[8] ImageAdjustWork` 迁至 `0x7ed00000`（`IMAGE1` 尾部）、`LoadDsp` bit 1 修复、约 5 秒 SD 热插拔恢复、`DSPAF` / `!DSP AF` 角标（含连续 3 次推理超时切换）、`StopDsp` 有界超时、`ChunkLoader` `DF_EX.BIN` 分块越界校验、读卡器写入 microSD 引导及 `0xc7a4` 诊断块默认关闭。
- **`v1.3.0-dsp-p35-v5x3`（GR IV v1.21）**：首个集成 GRMod 一键下载 K-3 Mark III v2.20 与本地 `DF_*.BIN` 生成器、Phase 3.5 CEVA-XM4 硬件主体识别及开源重训权重（`v5_x3.0` / `v5_x2.5`）版本，并提交上游 PR [`Maxwooow/Ricoh-GRMod#98`](https://github.com/Maxwooow/Ricoh-GRMod/pull/98)。
- **`v1.0.3` – `v1.2.5`（已归档 — GR IV v1.20）**：早期独立补丁与硬件唤醒验证阶段（已整理归档至 `archive/legacy-v120/` 与 `docs/release-notes/`）。

---

## 免责声明与开源协议

刷写第三方固件存在固有风险，刷机前请确保电池电量充足并保留官方固件用于随时恢复，使用本项目即代表您自行承担相关风险。

本仓库内所有原创代码、脚本、文档及自训 Blob 1 权重均采用 [MIT License](LICENSE) 开源。Ricoh、Pentax 为理光映像株式会社注册商标，本项目为独立社区研究，与理光官方无任何隶属关系。
