# emtl-OCR

**一个独立、可复现的轻量数字图像 OCR 研究项目。**

emtl-OCR 记录并复现一项面向四位数字本地图像的 OCR 研究：从固定数据集、人工标注、PyTorch 训练，到纯 Python + Pillow 推理，以及与 ddddOCR 的离线对比。

> **项目状态：P2 数据准备、人工标注、冻结及公开数据整理已完成（PR #4 已合并）；P3 训练重建已完成，并按原跨平台验收门槛以 `ACCEPTED WITH EXCEPTION` 结项；P4.1 纯 Python + Pillow 独立推理及 Validation 等价性验收已完成并合并（PR #8）；P4.2 三引擎 Benchmark 实施中；运行框架与物理机正式实验分开验收。** 本次公开数据集包含 1,300 张本地合成数字图像和人工标签，不涉及登录或身份验证用途。

## 研究目标

- 发布 1,300 张本地生成图像及其人工标签，并明确披露字体来源和第三方权利的不确定性。
- 重建 PyTorch 训练流程，记录配置、随机种子、日志和检查点。
- 在有限范围内比较最多三个 CNN 架构（包含历史 tiny-CNN Baseline）。
- 提供独立于 emtl 的纯 Python + Pillow 推理实现。
- 在同一组 200 张公开固定测试图片上比较 tiny-CNN、ddddOCR 1.4.11 和 1.6.1。
- 发布可检查的逐张预测、评估脚本和研究局限。

本项目处理的是本地合成四位数字图像，用于离线图像识别研究；数据不来自登录或身份验证系统，不用于认证决策。项目不包含远程图像采集、登录自动化、认证接口调用或反机器人机制规避功能。

## 历史基线（不可视为新实验）

| 实验 | 历史结果 | 证据限制 |
|---|---:|---|
| tiny-CNN 内部验证 | 216/220（98.18%） | 原始训练脚本和日志未恢复 |
| tiny-CNN 独立验收 | 96/100（96%） | 有逐张预测和标签记录，但原图缺失 |
| ddddOCR 独立验收 | 66/100（66%） | 历史 JSON 未记录准确版本 |
| tiny-CNN 前导零样本 | 10/10 | 历史验收记录 |

## 数据集

公开数据位于 [`datasets/`](datasets/)，包含：

| Split | 图片数 | 用途 |
|---|---:|---|
| train | 880 | 模型训练 |
| validation | 220 | 模型选择和调参 |
| test | 200 | 公开固定最终评估 |
| **合计** | **1,300** | |

图片统一存放在 `datasets/images/`，文件名为完整 64 位 SHA-256；`datasets/manifest.json` 记录图片身份、相对路径和固定划分；`datasets/labels.csv` 是唯一权威标签源，仅包含 `image_id,label` 两列。标签必须作为四位字符串处理，保留前导零。

原始归档包含 1,387 张 JPEG 图片。1,100 张原始有标签图片用于训练/验证划分，另有 200 张人工标注图片作为公开固定测试集。其余 87 张候选图片不公开。最初 20 张来自远程服务的探索图片不属于本数据集，也不公开。

训练/验证划分历史上使用来源分层 80/20 方法；来源分类和样本 ID 不公开。公开 Manifest 中的实际成员关系是权威划分依据，随机种子和方法说明不能单独重建隐藏的分层过程。

**测试集说明：** 200 张测试图片及其标签现在均为公开数据。它们仍保持固定测试集成员身份，但不再是保密盲测集。模型冻结前不得查看测试集评估结果，也不得用测试集进行训练、架构选择或超参数调整。

完整数据结构、审计命令和权利限制见 [`datasets/README.md`](datasets/README.md)。

## 研究阶段

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 历史资料恢复、数据完整性审计 | 可恢复部分完成；仍有缺失证据 |
| P1 | 研究方案、历史证据、许可证和工程规范 | 已合并 PR #1 |
| P2 | 固定划分、200 张人工标注、数据冻结及公开数据整理 | 已完成（PR #4 已合并） |
| P3 | 最多三个 CNN 模型的训练重建 | 已完成（ACCEPTED WITH EXCEPTION；18 次训练，跨平台配对 4/9 达标） |
| P4.1 | 纯 Python + Pillow 推理及 Validation 等价性验收 | 已完成并合并（PR #8） |
| P4.2 | 三引擎公开固定 Test Benchmark | 实施中；物理机正式实验待执行 |
| P5 | 开源交付、独立 Review 和发布审查 | 未开始 |

P2 操作历史见 [数据集协议](docs/research/p2-dataset-protocol.md) 和 [人工标注操作指南](docs/research/p2-operator-guide.md)。

## P3 训练重建

P3 使用固定的 A/B/C 三个 CNN 候选模型和三个随机种子。Ubuntu 24.04 LTS x86_64 是正式训练环境；Intel Mac x86_64 完整运行相同的九次训练，作为跨平台复现验证。两个平台合计 18 次训练。

| 模型 | 卷积通道 | FC1 | 参数量 |
|---|---|---:|---:|
| A | 3→8→16→24 | 128 | 83,888 |
| B | 3→6→12→16 | 64 | 29,812 |
| C | 3→8→16→32 | 96 | 83,736 |

固定环境为 conda-forge、Python 3.12、PyTorch 2.14.1 CPU Generic。训练配置、增强顺序、Checkpoint 规则、跨平台验收和命令见 [P3 训练协议](docs/research/p3-training-protocol.md)。

```bash
conda env create -f environment.yml
conda activate emtl-ocr-p3
python tools/train_models.py
python tools/audit_training_runs.py --root outputs/p3 --output outputs/p3/audit.json
```

P3 只使用 train/validation split，不读取 Test 指标进行模型选择。200 张图片及标签是公开固定测试集，P3 未生成 Test 预测或指标。P3 已选择并冻结 Ubuntu Model C、Seed 20261128 的 Checkpoint 身份；跨平台配对准确率仅 4/9 达到原定 1 个百分点阈值，因此整体状态为 `ACCEPTED WITH EXCEPTION`。详见 [P3 最终验收报告](docs/research/p3-final-acceptance.md) 和 [P3 实验产物 Manifest](docs/research/p3-artifact-manifest.json)。

## P4.1 独立推理

P4.1 使用 P3 正式冻结的 Ubuntu Model C / Seed 20261128 Checkpoint。推理运行时仅依赖 Python 标准库和 Pillow；PyTorch/NumPy 仅用于训练侧权重导出及参考验证。

```bash
python tools/export_inference_weights.py \
  --checkpoint /path/to/p3-frozen-best.pt \
  --output-dir models/tiny-cnn

python -m inference path/to/image.jpg --model-dir models/tiny-cnn

python tools/validate_inference.py \
  --dataset datasets \
  --model-dir models/tiny-cnn \
  --output-dir outputs/p4-validation
```

P4.1 已完成并合并 PR #8。Ubuntu 24.04 x86_64 固定 220 张 Validation 等价性验收结果：预处理 220/220 完全一致、8,800 个 Logits 满足容差、预测 220/220 一致，准确率保持 210/220（95.455%）。合并后 P4 专项 CI 与仓库通用 CI 均通过。当前尚未运行 Test Benchmark；P4.2 已获得实施批准，正在实现独立的 Benchmark Harness，正式 Test 实验仍须在指定 Ubuntu 物理机上运行。详见 [P4.1 推理协议](docs/research/p4-inference-protocol.md) 和 [P4.1 验收记录](docs/research/p4-inference-acceptance.md)。

## P4.2 三引擎 Benchmark（实施中）

正式比较对象为 tiny-CNN、ddddOCR 1.4.11 和 ddddOCR 1.6.1，使用固定 200 张 Test 图片。预测程序不读取标签；独立评估程序在预测文件 SHA-256 冻结后才读取 labels.csv。

- Ubuntu 24.04 x86_64 专用物理机；三个隔离虚拟环境共用 Ubuntu Python 3.11.*。
- ddddOCR 保留原生模型、预处理和解码；Benchmark 适配层将 ONNX Runtime intra/inter-op 线程限制为 1。
- 十个随机化冷启动区组；每个引擎单独计量 READY 前冷启动和 READY 后首次推理。
- 每引擎一轮 200 张预热，随后五轮热推理；逐张记录耗时和预测。
- Mean Latency 为主要性能指标；P50/P95 为次要指标；采用配对 Bootstrap、Wilson、精确 McNemar 和 Holm 校正。
- 独立进程监测 RSS、温度、CPU 频率及 CPU 2 空闲状态；临时调整 Governor 后恢复原值。

当前提交仅实现运行框架，不代表已经取得任何 Test 准确率或性能结果。正式实验结果、环境锁和 SHA-256 Manifest 将在专用物理机运行并检查后另行归档。详见 [P4.2 Benchmark 协议](docs/research/p4-benchmark-protocol.md)、[P4.2 验收记录](docs/research/p4-benchmark-acceptance.md) 和 [报告模板](docs/research/p4-benchmark-report-template.md)。

## 许可证与数据限制

源代码采用 MIT。文档、研究报告、数据集和人工标签按 CC BY 4.0 发布，但仅限于项目有权授权的权利范围。原始图像生成程序已丢失，历史使用字体的具体名称、版本和许可证无法恢复；该不确定性已在数据集说明中披露。CC BY 4.0 声明不授予未知第三方字体或其他第三方素材的权利，也不代表已完成独立法律核验。详见 [许可证说明](docs/licensing.md) 和 [数据集说明](datasets/README.md)。

## 独立性与研究诚信

本仓库独立于 riiy/emtl，不修改或依赖 emtl 运行时代码。第一阶段不发布 PyPI 包。推理运行时目标为 Pillow + Python 标准库；PyTorch 仅用于训练、权重导出和参考验证。

- 区分历史报告、实际恢复文件、用户提供的来源声明和新实验结果。
- 不伪造缺失的原始训练脚本、检查点或测试图片。
- 新训练标记为重建实验，不声称是历史训练的精确复现。
- 公开固定测试集不用于训练、模型选择或调参；正式评估应在模型冻结后进行。
- 即使新测试准确率低于 90%，也如实发布结果，不对同一测试集继续调参。
