# VisionTrust 运行手册（RUNBOOK）

本手册回答：如何启动、如何演示、每个核验结论从哪里来、实验数字如何解读、哪些事系统做不到。

## 1. 环境与启动

- JDK 21+（已验证 JDK 21.0.8）；无 Maven、无外部 Java 依赖。
- 浏览器：Chromium / Edge / Chrome 任一现代浏览器。
- 可选：Python 3（仅测试脚本，使用标准库）；Node 18+ 与 `playwright-core`（仅 UI 自动化与录屏）。

```powershell
cd visiontrust
.\build.cmd
java -cp out\classes medfsl.Main serve 7788
# 浏览器打开 http://127.0.0.1:7788/
```

编译失败排查：

- `build.cmd` 必须保存为 ASCII 或 GBK，避免中文 Windows `cmd` 把 UTF-8 注释当命令；
  本仓库的构建脚本已去除中文注释。
- `build.cmd` 会先创建 `out\` 再创建 `out\classes\`；也可直接查看 `out\sources.txt`。
- 端口被占用时换端口：`java -cp out\classes medfsl.Main serve 7790`。

## 2. 数据、模型与可复现实验

| 项 | 内容 |
| --- | --- |
| 数据 | `data/bloodmnist.npz`，来自 MedMNIST v2 BloodMNIST（28×28，8 类，train 11,959 / val 1,712 / test 3,421） |
| 数据许可 | CC BY 4.0；引用 Yang J, Shi R, Wei D, et al. MedMNIST v2. Scientific Data, 2023 |
| 模型 | `models/ours.bin`（默认）、`proto.bin`、`maml.bin`、`ce.bin`，以及 `edge_int8.bin` |
| 骨干 | ResNet12-lite，宽度 [16,32,64,128]，输出 128 维，约 69.8 万参数 |
| 主实验 | P1 新类 3-way 5-shot 15-query（300 episode）、P2 新类+固定光度漂移、P3 基类 5-way 5-shot |
| 实验原始数据 | `results/results.json`、`results/main.csv` |
| 既有完整实验报告 | `docs/engine-experiments.html` |

注意：

1. 系统默认 `ours` 是旧工程保存的权重，**不是**本界面用户上传后训练出来的模型。
2. P1 最佳一格是普通 ResNet12 + MVC+PAU：87.78%±0.54%，高于系统默认的 86.87%±0.65%；论文必须如实说明。
3. 分布对齐正则没有稳定收益；P2 的固定光度漂移没有造成明显下降；真实跨中心漂移尚未验证。
4. 300-episode 的置信区间来自既有实验；界面单样本的 softmax 置信度不是置信区间，也不是临床概率。

## 3. 演示脚本（约 50 秒）

1. 打开工作台，指出左上品牌、三栏结构（输入 / 视觉推理 / 可信核验）。
2. 点击「一键载入演示任务」：3 类 × 5 张支持 + 6 张待检。
3. 点击「运行推理」：观察样本 1 判为「嗜碱性粒细胞」，置信度 97.4%，原型推理约 0.2–1 ms。
4. 右侧默认声明 `该样本最可能是嗜碱性粒细胞。` → 点击「核验声明」→ 绿色「证据支持」。
5. 点「修改声明再核验」→「偷换类别」→ 点击「核验声明」→ 红色「已拦截：声明类别与视觉预测冲突」。
6. 再换「越界诊断」→ 点击「核验声明」→ 红色「已拦截：越界/绝对化表述“确诊”」。
7. 可切到「方法演进图谱」收尾（四阶段 / 统一坐标）。

对应真实接口输出见 `results/api_test_output.txt`。

## 4. 声明核验规则（透明可审计）

实现：`src/main/java/medfsl/web/WebServer.java#verify`。

| 检查 | 逻辑 | 结果级别 |
| --- | --- | --- |
| `scope` | 正则命中 `确诊 / 白血病 / 急性 / 用药 / 处方 / 治愈 / 100% / 百分之百 / 肯定 / 绝对 / 必然 / 一定` | `block`（已拦截） |
| `label` | 在声明中匹配 `Setup.BLOOD_CLASSES` 的 8 个全名；唯一且等于当前 top-1 为一致；不等于 top-1 为冲突；无明确类别/多类别为警告 | `pass / warn / block` |
| `confidence` | ≥80% 充足；60–80% 中等；<60% 证据不足 | `pass / warn` |
| `margin` | top-1 减 top-2 ≥15 个百分点为清晰，否则警告 | `pass / warn` |
| `retrieval` | BM25 返回 ≥1 条命中 | `pass / warn` |

最终结论：

- 存在 `block` → `blocked`「已拦截」；
- 否则存在 `warn` → `caution`「需谨慎」；
- 否则 → `supported`「证据支持」。

这些是**演示阈值与规则**，未经过临床验证，也不涵盖所有可能的幻觉形态（尤其自由文本的复杂蕴含关系）。
系统只能检查「声明是否超出当前证据」这类可操作信号，不证明用户声明为真。

## 5. 本地证据检索

- 文档：`data/evidence.json`，14 条：方法证据、系统证据、综述证据、数据证据、治理证据。
- 词元化：连续汉字取字符二元组（单字单独成词）；英文/数字取长度≥2的小写词。
- 打分：Okapi BM25（k1=1.5，b=0.65）；返回 top-3，`score` 为相对最高分的归一化词面相关性。
- `score` 不是事实正确率、不是临床证据等级；证据摘要由本项目撰写，每条附出处，使用前应查原文。

## 6. API 回归

```powershell
# 终端 A，起在 7799，避免和演示端口冲突
java -cp out\classes medfsl.Main serve 7799
# 终端 B
python tools\test_api.py --base http://127.0.0.1:7799
```

覆盖：state、演示任务 6 查询推理与 PCA、一致/冲突/越界/模糊/低置信度声明、上传后推理、证据接口。
本次实际输出已保存 `results/api_test_output.txt`。其中 6/6 只是演示冒烟的 top-1 与数据集标签一致，
不能当作泛化准确率。

可选 UI 冒烟：`tools/smoke_ui.js` 需要 Node 与 `playwright-core`（不在仓库内嵌 node_modules）。
设置 `PLAYWRIGHT_CORE` 为 playwright-core 的绝对路径或 `NODE_PATH` 后运行；它用本机 Edge 截取 `shots/`。
录屏脚本：`tools/record_demo.js`（使用 Playwright `recordVideo`，实际点击页面，输出约 45 秒原始画面）。

## 7. 常见故障

| 症状 | 处理 |
| --- | --- |
| `/api/state` 失败 | 确认启动日志有「VisionTrust 已启动」、端口正确、无其它进程占用 |
| 载入演示后推理报支持样本数不一致 | 刷新后重新「一键载入演示」；手工编辑支持集时每类样本数需一致且≥2 |
| 上传报图像解析失败 | 仅接受浏览器可解码的 PNG/JPG；系统自动缩放到 28×28 |
| 上传预测与原始 28×28 略有差值 | 上传图经浏览器解码、双线性缩放与 RGB 量化；见 `WebServer.upload` |
| 加载旧验证数据时乱码 | 本工程所有文本与 JSON 使用 UTF-8；终端设置 `chcp 65001` 或 `PYTHONIOENCODING=utf-8` |
| Java 编译报编码错误 | 使用 `javac -encoding UTF-8`（build 脚本已包含） |

## 8. 范围与已知限制（写论文/答辩时必须保留）

- 仅 8 类 BloodMNIST 的 28×28 显微图，不是任意自然图像，也不是完整血液病理诊断。
- 小样本结果依赖支持集与采样；界面的 3-way 演示不能代表全 8 类性能，更不是临床性能。
- 置信度未经温度缩放校准评估；仅作为原型相似度输出，系统用拒答阈值处理低置信度。
- 「证据支持」只表示声明与当前模型输出、阈值和范围规则一致，**不表示该医学判断正确**。
- 检索为词面 BM25，不做语义蕴含；核验为规则引擎，不调用 LLM；无多轮、多图、定位框或可解释注意力。
- 上传图仅存内存（`UPLOADS`），进程重启清空；未做成用户账户、持久化和并发生产服务。
- 没有临床专家盲审、外部多中心数据、前瞻性试验；不得用于医疗决策。
- 旧引擎实验的限制（对齐正则无稳定收益、固定漂移非真实漂移、CE+MVC+PAU 高于默认 ours）必须如实呈现。
