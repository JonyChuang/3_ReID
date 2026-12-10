# SGCA-ReID 实现报告

## 实现范围

实验代码部署于 `/root/SGCA-ReID`。现有 `/root/TransReID-SSL`、SGR-ReID 和历史实验目录用于核对基线及先验来源。模块入口、改动文件、训练与测试命令、E0–E7 消融以及固定样本可视化见同目录 `README.md`。

结构编码器将固定 CIConv-W 响应投影到 `[B,N,128]`，所有 Adapter 共用这份结构向量。每层将视觉 Patch 投影为 Q，将结构向量投影为 K/V，经深度卷积得到 `[B,4,32,N]`，再计算 `[B,4,32,32]` 通道注意力。Adapter 的输出投影回 768 维，在 MHSA 前残差加入 Patch。最终提取原 ViT 最后一层 CLS 和 BNNeck 特征。原文用多尺度增强主干及图像恢复监督，本实验用单尺度 ViT-B 和基线的 ID＋Triplet。 [论文](https://arxiv.org/html/2504.14075v1) · [原始实现](https://github.com/minyan8/imagine/blob/main/basicsr/models/archs/RetinexFormer_arch.py#L191)

## 参数与计算

| 256×128，总参数 | E0 | E1 | E2 |
|---|---:|---:|---:|
| Night600 | 89,386,792 | 92,253,656 | 92,253,656 |
| NightReID | 89,540,392 | 92,407,256 | 92,407,256 |

E1 与 E2 的新增参数相同，均为 2,866,864。理论新增卷积和矩阵乘为每图约 384.04M MAC，包括 12 层 Adapter 的 370.21M、结构 Patch Embedding 的 4.19M、CIConv-W 的 9.63M。实际 GPU 峰值显存与吞吐待测。

## 真实验收

| 数据集 | Train / Query / Gallery | 256×128 | 128×64 |
|---|---|---|---|
| Night600 | 14,462 / 2,180 / 14,351 | CPU 两步，通过全部 Adapter、共享结构编码及子集检索 | CPU 两步，全骨干更新及子集检索通过 |
| NightReID | 15,514 / 1,394 / 26,111 | CPU 两步，通过全部 Adapter、共享结构编码及子集检索 | CPU 两步，全骨干更新及子集检索通过 |

两套数据的训练身份与评估身份互斥。服务器当前 TransReID-SSL 和 E0 的同权重探针输出逐元素一致。256×128 和 128×64 的 E1、E2 零初始化输出与各自 E0 的最大绝对误差均为零。严格 SSL 初始化加载了全部 172 项检索主干状态，分类用的两项 SSL 预训练头不在必需集合中。

全尺寸测试检查了原始增强与打包 RGB 逐元素一致、有效区间、擦除掩码隔离、通道注意力形状，以及单图与不同批大小的评估特征一致性。与历史 Tuned CIConv-W 的同输入对照逐元素一致，并检查了空有效区。第一步只在输出投影得到有效局部分支梯度。第二步所有 12 层的 Q、KV 和输出投影，以及共享结构编码器均取得非零梯度。全骨干的补充测试验证了原始 Stem 权重实际更新。两套数据的全部 32 个训练和测试组合通过实际 YACS 合并检查。

实测日志及图在 `/root/data/sgca_reid/verification`。全尺寸源日志是 `night600_verified.log`、`nightreid_verified.log`，全骨干更新日志是 `night600_full_reduced.log`、`nightreid_full_reduced.log`。Night600 样本图是 `night600_smoke.png`，基线核对见 `baseline_and_splits.json`。

## 验收边界

服务器本次没有可见 CUDA。256×128 验收使用完整前向，反向更新 Adapter、共享结构投影和主干末层归一化。128×64 验收执行全骨干更新。两次均仅用于软件正确性，正式的 GPU 混合精度、显存峰值、训练吞吐及全量检索收益仍待验证。固定先验复用以往 Night600 Query 裁剪选出的参数，此来源会影响正式测试的独立性。
