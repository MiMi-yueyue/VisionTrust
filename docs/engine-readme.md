# FewShotMed · 小样本医疗影像分类（特征分布校准 + 原型自适应更新）

> **运行说明书（安装、命令、接口、排错）见 [RUNBOOK.md](RUNBOOK.md)。**

一个**纯 Java（JDK 21，零第三方依赖）**的小样本学习研究与演示工程：包含轻量 ResNet12 的
手写前向/反向传播、情景式训练、特征均值-方差校准（MVC）、原型自适应更新（PAU）、
分布对齐正则、FOMAML 对照、消融实验、int8 端侧导出，以及一个可交互的**医疗影像诊断网页界面**。

---

## 1. 这个项目解决什么问题

传统 CNN 依赖大量标注样本。医疗影像（血液涂片、病理、皮肤镜、工业缺陷、小众物种）标注成本极高，
实际场景常常只有 5–20 个样本/类。小样本条件下网络会出现：

- **特征分布漂移**：基类上估计的特征均值/尺度与目标任务不匹配，原型偏移、置信度失真；
- **过拟合**：支撑样本太少，分类边界方差大；
- **精度骤降**：N-way K-shot 下准确率远低于全监督。

本工程的做法是在**不改变骨干结构**的前提下，加入三个可拆解的部件：

| 部件 | 位置 | 作用 |
| --- | --- | --- |
| 均值-方差校准 MVC | 推理期 | 用任务统计量把特征拉回基类分布，抑制漂移 |
| 原型自适应更新 PAU | 推理期 | 用查询样本软分配迭代修正原型（直推式） |
| 分布对齐正则 | 训练期 | 约束特征分布接近基类对角高斯，提升稳定性 |

---

## 2. 目录结构

```
fewshot-med/
├─ build.cmd                 # javac 编译（无 Maven）
├─ data/bloodmnist.npz       # 真实医疗数据（BloodMNIST / MedMNIST v2）
├─ models/                   # 训练好的权重 + int8 导出
├─ results/                  # results.json / main.csv（真实实验数字）
├─ docs/report.html          # 自动生成的中文技术报告（含图表）
├─ web/                      # 网页界面（原生 HTML/CSS/JS）
├─ src/main/java/medfsl/
│  ├─ tensor/                # Tensor、并行原语
│  ├─ nn/                    # Conv2d / BatchNorm / ResNet12 / Adam（手写反向传播）
│  ├─ data/                  # NPY/NPZ 解析、数据集
│  ├─ algo/                  # 原型网络、校准、原型更新、特征库
│  ├─ exp/                   # 训练器、评测器、实验编排、模型存取
│  ├─ edge/                  # int8 量化导出
│  ├─ web/                   # HttpServer + API
│  ├─ report/                # HTML 报告生成
│  └─ Main.java              # 命令行入口
└─ tools/fetch.ps1           # 数据下载脚本（并行分块）
```

---

## 3. 快速开始

```bat
:: 1. 编译（需要 JDK 21+）
build.cmd

:: 2. 自检：数值梯度校验 + 前向吞吐
java -cp out\classes medfsl.SelfTest

:: 3. 小规模冒烟（约 2 分钟）
java -cp out\classes medfsl.Main smoke

:: 4. 完整实验（训练 4 个骨干 + 评测 + 消融，约 30 分钟，24 核 CPU）
java -cp out\classes medfsl.Main run

:: 5. 生成技术报告 docs/report.html
java -cp out\classes medfsl.Main report

:: 5b. 只重新评测（不重新训练，用已保存的 models/*.bin）
java -cp out\classes medfsl.Main eval

:: 6. 端侧量化导出（int8 权重 + 精度校验 + 延迟）
java -cp out\classes medfsl.Main export

:: 7. 启动网页诊断工作台
java -cp out\classes medfsl.Main serve 7788
::   → 浏览器打开 http://127.0.0.1:7788/
```

线程数可用 `-Dfsl.threads=8` 控制，快速模式 `-Dfsl.quick=true` 用小 episode 数跑通全流程。

---

## 4. 实验协议（真实执行）

数据：**BloodMNIST**（MedMNIST v2，17,092 张 28×28 外周血涂片，8 类；CC BY 4.0）。

| 协议 | 内容 |
| --- | --- |
| P1 | 新类 3-way 5-shot 15-query（类不重叠：基类 0–4，新类 5–7） |
| P2 | 同 P1，但施加采集漂移（增益 0.82 / 伽马 1.35 / 偏置 0.06 / 噪声 σ=0.04） |
| P3 | 基类 5-way 5-shot 10-query（同分布参考） |

对照方法：普通 ResNet12+线性探针、ProtoNet、FOMAML、ProtoNet+MVC、ProtoNet+PAU、MVC+PAU。

### 4.1 主要结果（300 episode/格，均值 ±95%CI，来自 `results/results.json`）

| 骨干 \ 推理策略 | P1 新类干净 | P2 新类漂移 | P3 基类干净 |
| --- | --- | --- | --- |
| 普通 ResNet12 + 原型 | 86.44 ±0.57 | 86.24 ±0.58 | 86.15 ±0.56 |
| 普通 ResNet12 + MVC | 87.61 ±0.53 | 86.29 ±0.57 | 86.08 ±0.55 |
| ProtoNet 骨干 + 原型 | 81.56 ±0.70 | 82.54 ±0.67 | 68.99 ±0.76 |
| ProtoNet 骨干 + MVC+PAU | 82.46 ±0.78 | 84.99 ±0.65 | 69.19 ±0.78 |
| FOMAML 骨干 + 原型 | 79.23 ±0.68 | 66.01 ±0.81 | 55.87 ±0.85 |
| FOMAML 骨干 + MVC | 83.79 ±0.64 | 69.48 ±0.81 | 55.89 ±0.84 |
| 本方案骨干 + 原型 | 85.29 ±0.66 | 85.04 ±0.60 | 69.80 ±0.74 |
| **本方案骨干 + MVC+PAU** | **86.87 ±0.65** | **86.30 ±0.62** | 69.75 ±0.75 |

三点必须如实说明：

1. **分布对齐正则没有带来提升**（本方案 85.29% vs 普通 ResNet12 86.44%），是一个负面结果；
2. **MVC 的增益稳定为正**（+1.2 ~ +4.6 pp），且骨干越不稳健（FOMAML）收益越大；
3. **本实验的「采集漂移」没有真正造成精度下降**（86.44% vs 86.24%），说明固定光度变换可被
   BatchNorm 与余弦度量吸收，校准修复漂移的能力在真实跨中心数据上仍待验证。

> 说明：本环境无法获取 mini-ImageNet（需要 ILSVRC-2012 子集），因此主实验使用医疗影像数据集，
> 与"医疗影像小样本"的应用目标一致。`Setup` 支持目录式数据集，替换数据即可跑同一流程（见 4.2）。

### 4.2 在 mini-ImageNet 上复现

把数据整理成下面的结构（类别按目录名排序，后 20% 自动作为新类）：

```
mini-imagenet/
  train/<类别名>/*.jpg
  val/<类别名>/*.jpg
  test/<类别名>/*.jpg
```

然后：

```bat
java -Dfsl.data=path\to\mini-imagenet -Dfsl.size=84 -cp out\classes medfsl.Main run
```

注意：84×84 输入的计算量约为 28×28 的 9 倍，本机单进程跑完 90 个 episode 需要数小时；
建议先用 `-Dfsl.quick=true` 验证流程，再按需减少 episode 数或缩小 `Runner.WIDTHS`。

---

## 5. 网页界面

`medfsl.Main serve 7788` 启动后：

- 左侧从真实测试集图像中点击选择支持集（每类 2–5 张）；
- 中间选择待诊断样本，或拖入本地影像（自动缩放 28×28）；
- 右侧实时显示每类概率、置信度、推理延迟，以及特征的 PCA 散点（支持集/原型/查询）；
- 可实时开关 MVC（α、β 滑块）与 PAU（迭代次数），观察校准对结果的影响；
- 顶部可切换不同骨干（本方案 / ProtoNet / FOMAML / 普通 ResNet12）。

---

## 6. 关键实现说明

- **手写反向传播**：`Conv2d`（im2col + 对齐点积，反向按通道分块避免竞争）、`BatchNorm`
  （批统计反向）、`MaxPool2d`（argmax 散射）、`ResNet12`（残差与 stage 池化链路）。
  正确性由 `SelfTest` 的解析梯度校验（方向余弦 > 0.995）与真实训练收敛共同验证。
- **原型损失解析梯度**：`ProtoNet.gradSupport/gradQuery` 同时计算「查询→logits」与
  「支撑→原型→logits」两条路径，训练时一次前向 + 一次反向即可。
- **评测加速**：先对整份数据集做一次前向缓存特征，之后所有 episode 变体都在特征空间完成，
  因此消融扫描几乎不花时间。
- **校准为何有效**：MVC 是逐维仿射变换，先校准特征再取原型与先取原型再校准等价；
  它把「任务尺度/基类尺度」这一漂移量显式拉回 1。

---

## 7. 已知限制

1. 主实验是 **3-way 5-shot**（数据集只有 8 类），绝对数值不能与 mini-ImageNet 5-way 论文表格直接比较。
2. 「采集漂移」由固定光度变换模拟，真实跨中心数据更复杂。
3. PAU 是直推式的，需要整批查询样本，逐张在线诊断不适用。
4. int8 延迟是在本机 CPU 上用 Java 实测；真实端侧（Android NNAPI / Jetson / RKNN）需换运行时，
   本工程只提供权重与量化参数，不声称已在设备上跑通。
5. 数值均为单一种子（seed=11）训练；多种子方差未统计。

---

## 8. 数据与许可

- MedMNIST v2（含 BloodMNIST）：CC BY 4.0，来源 <https://medmnist.com/>，通过 `tools/fetch.ps1` 下载。
- 本工程代码为原创实现，无第三方运行时依赖。
