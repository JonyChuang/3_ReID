# SGCA-ReID

在独立的 `/root/SGCA-ReID` 中复用 TransReID-SSL `fc39e88` 的全局 ViT-B/ICS 路径。训练和测试输出位于 `/root/data/sgca_reid/<dataset>/<variant>`。

## 方法

给定单张 RGB，视觉主干使用原有 SSL Stem、CLS、位置编码和 12 个 Transformer Block。在线执行一次已有的 Tuned CIConv-W（`scale=1.4`，强度分母稳定项 `0.003`），再用共享可训练的单通道卷积映射到每个 Patch 的结构向量。默认输入下，结构图为 `[B,1,256,128]`，结构向量为 `[B,128,128]`。RGB Patch 的网格和结构卷积的步距由实际 PatchEmbed 读取。

每层 Adapter 从当前 RGB Patch 生成 Q，从共享结构向量生成 K、V。线性映射与 3×3 深度卷积后，三个张量均为 `[B,4,32,N]`。Q、K 沿空间维归一化，注意力为 `[B,4,32,32]`，通道匹配结果乘 V 并投影回 768 维。投影层在全部基线初始化和 SSL 加载后创建，默认权重、偏置均为零。残差注入 Patch，原 CLS 随本层 MHSA 与 Patch 交互。推理为单图前向，读出最后一层 CLS 对应的 768 维 BNNeck 特征。损失权重、ID/Triplet 计算、SGD、PK 采样、数据增强与距离计算沿用基线。

训练时，结构输入与 RGB 共用同一次 Resize、Flip、Pad、Crop。Random Erasing 在标准化 RGB 路径继续使用原实现。结构路径屏蔽擦除及填充像素，并去掉高斯卷积支持域与无效区域相交的位置。测试时用配置的均值和标准差把输入还原到 `[0,1]` 再提取 CIConv-W。

论文模型使用多尺度增强主干，在通道自注意力后接结构交叉注意力。这里采用单尺度 ViT 网格，在普通视觉 MHSA 前以低维零初始化残差调整 Patch。官方 `Cross_attention` 的 Q/K/V 来源、深度卷积、每头温度和通道矩阵得以保留。 [论文](https://arxiv.org/html/2504.14075v1) · [官方 Cross_attention](https://github.com/minyan8/imagine/blob/main/basicsr/models/archs/RetinexFormer_arch.py#L191)

## 服务器命令

```bash
cd /root/SGCA-ReID/transreid_pytorch
bash run_sgca.sh train night600 E2
bash run_sgca.sh test  night600 E2
bash run_sgca.sh train nightreid E2
bash run_sgca.sh test  nightreid E2
```

将末尾的 `E2` 替换为表中的变体即可运行相应训练和测试。测试默认读取该变体的 `transformer_120.pth`，也可追加 `TEST.WEIGHT /path/to/model.pth`。

| 变体 | 配置 |
|---|---|
| E0 | 原始 TransReID-SSL，全局 CLS |
| E1 | RGB Patch 特征生成 K、V，共享投影参数量与 E2 完全相同 |
| E2 | Tuned CIConv-W、通道 SGCA，Block 1–12，MHSA 前 |
| E3 | E2 加固定种子空间置换，各结构向量完整保留 |
| E4 | E2 改空间注意力，维度为 `[B,4,N,N]` |
| E5 | 只在 Block 1–4 加入 Adapter |
| E6 | 只在 Block 5–8 加入 Adapter |
| E7 | 只在 Block 9–12 加入 Adapter |

层编号从 1 开始。可追加 `SGCA.INSERT_POSITION post_mhsa`、`SGCA.USE_DWCONV False`、`SGCA.LR_FACTOR 1.0` 和 `SGCA.DIAGNOSTICS_PERIOD 1`。MHSA 后插入时，第 12 层 Patch 到最终 CLS 没有直接传播路径。低频日志会记录各层残差比例、输出权重及梯度范数、归一化熵，以及结构投影梯度、单步 ID/Triplet、CUDA 峰值显存和训练速度。

## 验证与固定样本可视化

```bash
PY=/root/miniconda3/envs/QREID/bin/python
"$PY" -m tools.check_sgca night600 --size 256 128
"$PY" -m tools.check_sgca nightreid --size 256 128
"$PY" -m tools.visualize_sgca --config configs/sgca/night600.yml \
  --weight /root/data/sgca_reid/night600/E2/transformer_120.pth \
  --image /path/to/crop.jpg --output /root/data/sgca_reid/night600/E2/structure_sample.png
```

可视化逐层输出 SGCA 前后 Patch 特征范数、残差范数，以及基线视觉 MHSA 的 CLS 到 Patch 注意力。通道注意力熵由通道矩阵计算。

## 文件与开销

新增 `model/sgca.py`、`model/sgca_structure.py`、`model/sgca_diagnostics.py`、`datasets/sgca_transform.py`、`configs/sgca/{night600,nightreid}.yml`、`run_sgca.sh`、`tools/check_sgca.py` 和 `tools/visualize_sgca.py`。沿用现有 Night600 和 NightReID 数据读取器。基线接入点位于 `config/defaults.py`、`datasets/make_dataloader.py`、`model/backbones/vit_pytorch.py`、`model/make_model.py`、`solver/make_optimizer.py`、`loss/make_loss.py`、`processor/processor.py` 和 `test.py`。

默认每层增加 236,164 个参数，共享结构投影增加 32,896 个参数，E1 与 E2 均增加 2,866,864 个参数。256×128 下新增矩阵乘与卷积约 384.04M MAC/图（E2），包括 12 个 Adapter、共享投影与 CIConv-W。此估算按乘加计数，逐元素运算、归一化、Softmax 与诊断单独计费。

这版沿用已调优的 CIConv-W 参数。历史调参使用了 Night600 Query 裁剪，论文级独立评估需要在训练或独立验证裁剪上重选，或明确标注历史参数来源。像素结构响应也包含灯光与背景，高稳定度本身无法确定身份匹配收益。
