[**简体中文**](https://github.com/chengshu228/MassSpectra/blob/main/README.md)　|　[English](https://github.com/chengshu228/MassSpectra/blob/main/README.en.md)

# 从质谱到分子结构 · Mass spectra to SMILES

把质谱峰序列视作输入语言，把分子结构的 SMILES 表示视作目标语言。项目比较循环神经网络和 Transformer 如何从谱图生成候选结构。

[研究介绍](https://chengshu228.github.io/projects/spectra/)

**代码位于两个实验分支。** 当前 `main` 分支提供导航，点击下表可直接打开实现和训练脚本。

| 实验分支 | 模型实现 | 训练入口 |
| --- | --- | --- |
| [Seq2Seq](https://github.com/chengshu228/MassSpectra/tree/seq2seq) | [循环编码器与解码器](https://github.com/chengshu228/MassSpectra/blob/seq2seq/seq_to_seq.py) | [train.py](https://github.com/chengshu228/MassSpectra/blob/seq2seq/train.py) |
| [Transformer](https://github.com/chengshu228/MassSpectra/tree/transformer) | [多头注意力与编码器、解码器](https://github.com/chengshu228/MassSpectra/blob/transformer/transformer.py) | [train_transformer.py](https://github.com/chengshu228/MassSpectra/blob/transformer/train_transformer.py) |

## 从数据到预测

1. 对照[质谱预处理](https://github.com/chengshu228/MassSpectra/blob/transformer/prepare_mass_spectra.py)和 [SMILES 预处理](https://github.com/chengshu228/MassSpectra/blob/transformer/prepare_smiles.py)，查看源序列与目标序列如何配对。
2. 阅读[词表构建](https://github.com/chengshu228/MassSpectra/blob/transformer/build_vocab.py)，结合[词元频率图](https://github.com/chengshu228/MassSpectra/tree/transformer/figure)检查长尾分布。
3. 在[训练配置](https://github.com/chengshu228/MassSpectra/blob/transformer/config.py)中查看序列长度和批大小，再读上表中的训练入口与[测试笔记](https://github.com/chengshu228/MassSpectra/blob/transformer/test.ipynb)。

## 获取代码

```bash
git clone --branch transformer https://github.com/chengshu228/MassSpectra.git
cd MassSpectra
git switch seq2seq
```

前两行获取并进入 Transformer 分支，最后一行可选，用于切换到 Seq2Seq。比较长分子序列前，建议同时检查配置中的 `pad_smiles` 和 `tgt_num_steps`，两者默认分别为 200 和 100。训练代码使用 PyTorch 和 `d2l`，需另行准备配对数据并核对 `data_loc` 路径，比较模型时应使用同一词表和数据划分。仓库未随附可直接推理的完整训练权重。生成的字符串是候选结构，仍需检查化学有效性和谱图一致性。
