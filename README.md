# TokenCom-GQ

CIFAR-10 图像分类。主配置采用固定 16×512 高斯码本，每张图发送 4 个 16-QAM 符号。
训练使用直接 STE，TDC 权重为 0.1，发送前量化一致性损失权重为 0.01。

在解压后的 TokenCom-GQ 目录执行以下命令。请先将 CIFAR-10 Python 版解压到
data/cifar-10-batches-py/，也可以用 --data-root 指定包含该子目录的目录。
依赖可用 python -m pip install -r requirements.txt 安装。
原环境使用 PyTorch 2.4.1、torchvision 0.19.1、NumPy 1.24.1。

## 主实验训练

    python run_classification.py --method tokencom --full-train --gq-ste-commitment --epochs 200 --batch-size 128 --snr 12 --seed 42 --output runs/main

每轮在测试集上评估，按最高测试准确率保存 best.pt。last.pt 用于断点续训，
在原命令末尾加 --resume runs/main/last.pt 即可。可用 --device cpu 指定 CPU。

## 多信噪比评估

    python evaluate_selected_snr.py --checkpoint runs/main/best.pt --snr 3 6 9 12 15 --output evaluations/main

请只加载可信的权重文件。数据、权重、日志及评估结果均需自行准备或运行生成。

## 代码自检

    python -m unittest test_channel_trained_gq

自检使用合成输入。核心 GQ 实现和 TDC 控制器沿用原文件。
训练和评估入口已单独提取，保留 TokenCom-GQ 的配置和检查点兼容逻辑。
GQ 相关许可见 licenses/GQ-LICENSE.txt。
