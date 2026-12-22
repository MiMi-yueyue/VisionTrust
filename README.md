# VisionTrust · 可信视觉推理演示系统

> 面向《人工智能》期末课程论文主线 B 的配套系统：**小样本视觉分类 + 本地证据检索 + 声明级幻觉拦截**。
> 纯 Java 21 后端（无 Maven、无第三方依赖）+ 原生 HTML/CSS/JS 前端；所有推理与检索均在本机完成。

> [!IMPORTANT]
> 本项目是课程研究性演示，**不是医疗器械**，不提供白血病分型、临床诊断或治疗建议。演示结论只表示「给定支持集内的原型相对相似度」。

![VisionTrust 工作台](docs/assets/ui-workbench.png)

## 1. 它解决什么

综述主线 B 关心「符号推理 → 神经推理 → 大模型推理 → 检索增强与幻觉抑制」。本项目没有把综述做成静态 PPT，而是把其中最关键的**证据闭环**做成一个可运行的小型系统：

1. **感知**：从 BloodMNIST 的真实 28×28 外周血细胞图像中，用 ResNet12 提取特征，依据支持集原型做 3-way 5-shot 分类；
2. **校准**：可选均值-方差校准（MVC）与原型自适应更新（PAU）；
3. **证据检索**：使用本地中英文字符 n-gram BM25，从 14 条带出处的证据条目中检索方法依据；
4. **声明核验**：对用户写下的自然语言声明做确定性检查——类别是否与 top-1 一致、置信度是否足够、top-1/top-2 间隔、是否出现「确诊/100%/肯定」等越界或绝对化表述——再给出「证据支持 / 需谨慎 / 已拦截」与有据陈述。

它**不是**视觉语言大模型，也不宣称实现了通用 RAG。检索与核验模块是透明、可审计的课程演示实现，定位与限制在界面和论文中均有说明。

## 2. 界面

- **推理工作台**：载入演示任务 → 运行推理 → 查看 top-1/类别分布/PCA 特征空间/推理轨迹 → 输入或选择声明 → 核验。
- **方法演进图谱**：四阶段演进 + 统一分析坐标，对应论文主线。
- **本地证据库**：查看全部证据条目的主张、解释、出处与标签。

| 一致声明：证据支持 | 越界诊断：已拦截 |
| --- | --- |
| ![证据支持](docs/assets/ui-supported.png) | ![已拦截](docs/assets/ui-blocked.png) |

## 3. 快速开始

环境：JDK 21+；Windows / macOS / Linux（说明以 Windows 为例）。

```bat
:: 1. 编译（无 Maven、无第三方依赖）
build.cmd

:: 2. 启动工作台（端口可自定）
java -cp out\classes medfsl.Main serve 7788

:: 3. 浏览器打开
:: http://127.0.0.1:7788/
```

macOS / Linux：

```bash
bash build.sh
java -cp out/classes medfsl.Main serve 7788
```

首次打开点击「一键载入演示任务」会自动选好 3 类 × 每类 5 张支持 + 2 张待检；再点「运行推理」。
也可以上传自己的 PNG/JPG（仅在本机内存中缩放到 28×28 后推理，不写入磁盘），或展开「从真实测试画廊调整样本」手工选择。

> 数据与权重均已随仓库提供：`data/bloodmnist.npz`（34 MB，MedMNIST v2 BloodMNIST，CC BY 4.0）与 `models/*.bin`（12 MB）。若数据缺失，见 `RUNBOOK.md` 的来源与复现说明。

## 4. 界面操作路径

1. 打开工作台 → 顶部「一键载入演示任务」。
2. 点击「运行推理」，约 10 ms 后左侧出现 top-1、97.4% 置信度、类别分布、PCA 与推理轨迹。
3. 右侧「待核验声明」默认填入一致的 top-1 声明；点「核验声明」→ **证据支持**，并展示 5 项检查、有据陈述与 3 条检索证据。
4. 点「修改声明再核验」，选择「偷换类别」或「越界诊断」→ 系统分别因**类别冲突**、**越界/绝对化表述**返回**已拦截**。
5. 左侧导航可切换到「方法演进图谱」「本地证据库」。

## 5. HTTP API

服务默认只绑定 `127.0.0.1`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/state` | 类别、64 张真实测试画廊、模型列表、实验摘要、证据条数 |
| POST | `/api/predict` | 小样本原型推理；返回 `queries[].probs/confidence/pred`、`drift`、`latencyMs`、`pca` |
| POST | `/api/upload` | `{ "dataUrl": "data:image/png;base64,..." }` → `{ "id": -1 }`（仅存内存） |
| POST | `/api/verify` | 声明核验；返回 `verdict/headline/checks/evidence/report/latencyMs` |
| GET | `/api/evidence` | 返回 14 条本地证据原文 |
| GET | `/img?id=<N>` | 测试集或已上传图像（28×28 PNG） |

示例（演示任务）：

```json
POST /api/predict
{
  "model": "ours",
  "support": [[472,3105,302,1751,2872],[1129,1305,847,566,669],[301,1299,1787,3160,1755]],
  "query": [2433,700,4,2611,291,2121],
  "calib": {"on": true, "alpha": 0.4, "beta": 0.3},
  "pau": {"on": true, "iters": 2, "lambda": 0.4}
}

POST /api/verify
{
  "claim": "该样本最可能是嗜碱性粒细胞。",
  "predName": "嗜碱性粒细胞",
  "confidence": 0.9742,
  "classNames": ["嗜碱性粒细胞","嗜酸性粒细胞","有核红细胞"],
  "probs": [0.9742,0.0093,0.0165]
}
```

`/api/verify` 的规则全部在 `src/main/java/medfsl/web/WebServer.java` 中，可逐条审计；检索实现位于 `EvidenceBase.java`。

## 6. 测试与实测结果

```bat
:: API 回归（Python 3 标准库，服务需在 7799 端口运行）
python tools\test_api.py --base http://127.0.0.1:7799
```

本次提交实际运行结果（`results/api_test_output.txt`）：

- 演示任务 6 个查询样本 top-1 全部与数据集标签一致；8 次 HTTP 往返中位延迟两次本机运行分别为 10.5 ms 与 4.4 ms（
  **n=6 仅冒烟，不是泛化精度评估**）；
- 声明核验：一致声明 → `supported`；偷换类别 → `blocked`（类别冲突）；
  越界诊断 → `blocked`（适用范围越界）；模糊声明、低置信度合成用例 → `caution`；
- 上传 BloodMNIST 测试图 #4 → 预测「嗜碱性粒细胞」，置信度 88.15%，单次原型推理 0.19 ms；
- 证据检索返回 3 条，E01/E11/E10 等可追溯出处；上传接口只写内存。

底层小样本引擎在 BloodMNIST 上的既有 300-episode 实验（来自 `results/results.json`，非本次界面冒烟外推）：

| 骨干 / 推理策略 | P1 新类干净 | P2 新类采集漂移 | P3 基类干净 |
| --- | ---: | ---: | ---: |
| 普通 ResNet12 + 原型 | 86.44 ± 0.57 | 86.24 ± 0.58 | 86.15 ± 0.56 |
| 普通 ResNet12 + MVC+PAU | 87.78 ± 0.54 | 86.04 ± 0.57 | 86.47 ± 0.56 |
| 本方案骨干 + 原型 | 85.29 ± 0.66 | 85.04 ± 0.60 | 69.80 ± 0.74 |
| **本方案骨干 + MVC+PAU（系统默认权重）** | **86.87 ± 0.65** | **86.30 ± 0.62** | 69.75 ± 0.75 |
| FOMAML 骨干 + 原型 | 79.23 ± 0.68 | 66.01 ± 0.81 | 55.87 ± 0.85 |

必须同时说明的限制：在 P1 上普通 ResNet12 + MVC+PAU 的 87.78 反而高于系统默认的本方案权重（86.87），因此不宣称本系统 SOTA；分布对齐正则没有稳定收益；P2 的固定光度漂移未使基线明显下降（86.44 → 86.24），
说明「校准修复真实跨中心漂移」仍待外部数据验证；P3 新类/基类差异较大，不能只看最好一格。

## 7. 目录

```text
visiontrust/
├─ build.cmd / build.sh          # 纯 JDK 构建
├─ src/main/java/medfsl/
│  ├─ nn/ tensor/ data/ algo/ exp/ edge/   # ResNet12、原型、MVC、PAU、数据与权重
│  ├─ web/WebServer.java         # HTTP API、声明核验、静态文件
│  ├─ web/EvidenceBase.java      # 本地证据 BM25
│  └─ report/                    # 底层实验 HTML 报告生成器
├─ web/                          # 前端（原生 HTML/CSS/JS，无构建步骤）
├─ data/bloodmnist.npz           # BloodMNIST（CC BY 4.0）
├─ data/evidence.json            # 14 条本地方法/数据/治理证据
├─ models/                       # 4 个已训练模型 + int8 导出
├─ results/                      # 主实验、消融、接口测试输出
├─ tools/test_api.py             # API 回归
├─ tools/smoke_ui.js             # Playwright UI 冒烟（可选，需自备 playwright-core）
├─ docs/                         # 论文图表与报告
├─ paper/                        # 课程论文 PDF / DOCX
└─ demo/                         # ≤60 秒演示视频
```

底层完整的训练/评测/量化说明另见 `docs/engine-experiments.html`（由本仓库报告生成器保存）。
新增证据库、核验规则、阅读顺序与答辩口径详见 `RUNBOOK.md`。

## 8. 论文与视频

- 课程论文：`paper/202425220702_冯煜明_面向计算机视觉的可信推理技术综述.pdf`（同名 DOCX 提供可编辑版）
- 演示视频：`demo/VisionTrust_demo_60s.mp4`（≤60 秒，录制真实产品操作）
- GitHub 仓库：<https://github.com/MiMi-yueyue/VisionTrust>

## 9. 引用与许可

- 代码：MIT License（见 `LICENSE`）。
- 数据：BloodMNIST / MedMNIST v2，Yang et al., *Scientific Data* 2023，CC BY 4.0；使用时请保留原始来源署名。
- 证据库文字为本项目为课程演示撰写的方法摘要，不能替代原论文；每条均附原始出处。
- 项目未调用在线大模型、未使用用户提供的私有医疗数据。

## 10. 质检与复现记录

- 交付质检报告：[QA_REPORT.md](QA_REPORT.md)
- 论文与源稿说明：[paper/README.md](paper/README.md)
- 演示视频时间线、抽帧与音频质检：[demo/README.md](demo/README.md)
- 可复现脚本：`tools/test_api.py`（API）、`tools/smoke_ui.js`（UI）、`tools/record_demo.js`（真实录屏）
- 代码重建：删除 `out/` 后 `build.cmd` 退出码 0，生成 53 个 class 文件；接口回归 `ALL PASS`。
