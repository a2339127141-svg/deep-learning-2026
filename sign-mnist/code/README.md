# Sign Language MNIST · 手语字母识别

基于 **Sign-MNIST** 数据集的 CNN 图像分类实验：输入 28×28 灰度手语字母图，输出 24 个字母（A-Y，不含 J、Z）。

## 1. 数据集

| 项目 | 说明 |
| --- | --- |
| 类别 | 24 类静态美国手语字母 A-Y（J、Z 为动态手势，未包含） |
| 图像 | 28×28 灰度单通道 |
| 文件 | `sign_mnist_train.csv`、`sign_mnist_test.csv` |
| 规模 | 训练集 27,455 张；测试集 7,172 张 |
| 格式 | CSV，第一列为标签，后 784 列为像素值 |
| 获取 | ShowMeAI 有百度网盘分流，无需外网：<https://www.showmeai.tech/> |

**标签映射（关键）**：原始标签 0~24，其中 0~8 → A~I，**9~24 → K~Y**（跳过 J）。本项目代码已自动处理，无需手动改标签。

把两个 CSV 放到 `data/` 目录：

```
sign_mnist_project/
├── data/
│   ├── sign_mnist_train.csv
│   └── sign_mnist_test.csv
└── ...
```

## 2. 安装依赖

```bash
cd sign_mnist_project
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. 完整流程

```bash
# ① 看数据样本（可选，生成 samples.png）
python visualize.py --data data --output samples.png

# ② 训练（CPU 即可，10~20 个 epoch）
python train.py --data data --epochs 15 --model simple
# 更强的模型：--model deep

# ③ 评估（测试集准确率 + 混淆矩阵 + 分类报告）
python evaluate.py --weights checkpoints/simple_best.pt

# ④ 单张图片 / CSV 某一行预测
python predict.py --weights checkpoints/simple_best.pt --image my_hand.png
python predict.py --weights checkpoints/simple_best.pt --csv data/sign_mnist_test.csv --row 0
```

## 4. 文件说明

| 文件 | 作用 |
| --- | --- |
| `dataset.py` | CSV 加载、标签映射、训练/验证划分、数据增强 |
| `model.py` | `SignCNN`（42 万参数）与 `SignCNNDeep`（87 万参数） |
| `train.py` | 训练循环，按验证集准确率保存最佳权重 |
| `evaluate.py` | 测试集评估、混淆矩阵、分类报告 |
| `predict.py` | 单图预测，输出 Top-3 字母与置信度 |
| `visualize.py` | 24 类样本网格可视化 |
| `plot_history.py` | 绘制训练/验证曲线 |
| `interactive_demo.py` | **交互式演示菜单**（单图/抽签/24连测/摄像头/模型信息） |
| `demo_photo.py` | 拍照识别演示（按空格拍照，适合现场） |
| `make_demo_images.py` | 生成 24 个字母的高置信度演示图 |

注意：训练曲线脚本用法 `python plot_history.py --csv checkpoints/simple_history.csv`。

## 5. 实验结果（已于真实数据集跑通）

- 简单 CNN 训练 15 个 epoch，CPU 耗时 1.6 分钟；
- 最佳验证准确率 **99.93%**，测试集准确率 **98.62%**（7,172 张）；
- 易混淆对集中在手势相近的字母：Y→V（26 张）、M→V（11 张）、I→H（7 张）；
- 权重、混淆矩阵、训练曲线、分类指标均在 `checkpoints/`。

完整结果见 `/workspace/实验报告.html`。

## 6. 摄像头演示

```bash
# 本地窗口版
python demo_camera.py --weights checkpoints/simple_best.pt

# 网页版（答辩/平台展示）
python demo_app.py --weights checkpoints/simple_best.pt
# 公网临时链接：python demo_app.py --weights checkpoints/simple_best.pt --share
```

把手放进画面中央白框，保持稳定约 0.5 秒即可识别。按键 `q` 退出、`c` 清空、空格暂停。
演示技巧与限制见 `/workspace/摄像头演示指南.md`（重要：数据集为实验室静态条件，需模仿其采集环境）。

新增文件：`demo_utils.py`（公共工具）、`demo_camera.py`（本地版）、`demo_app.py`（网页版）、`demo_photo.py`（拍照版）。

## 7. 现场演示（老师面前演示训练 + 交互）

先备份权重（现场训练会覆盖），再依次演示：

```bash
copy checkpoints/simple_best.pt checkpoints/simple_best_backup.pt   # Windows
python train.py --data data --epochs 15 --model simple --batch-size 128 --device cpu
python evaluate.py --weights checkpoints/simple_best.pt --data data --batch-size 256
python interactive_demo.py --weights checkpoints/simple_best.pt
```

交互菜单推荐演示顺序：`6`（模型信息）→ `2`（测试集抽签）→ `3`（24 字母连测）→ `1`（单图识别）。摄像头放最后，不稳定就用文件预测。

**完整分镜剧本、讲解话术、老师常见提问与兜底方案见 `/workspace/现场演示剧本.md`。**

## 8. 注意

- 数据已随项目提供，位于 `data/`；重新下载后覆盖同名文件即可。
- 所有 matplotlib 图表使用英文标签，避免不同系统缺中文字体导致乱码。
