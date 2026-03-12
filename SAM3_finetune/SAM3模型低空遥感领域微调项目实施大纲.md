# SAM3模型低空遥感领域微调项目实施大纲

## 1. 项目目标与交付边界

### 1.1 项目目标

围绕 SAM3 在低空遥感场景中的目标检测与分割能力，完成一套可落地的微调方案，使模型在以下典型场景中具备稳定可复现的表现：

- 无人机低空巡检中的小目标识别与分割
- 倾斜视角航拍中的目标定位与边界提取
- 多尺度地物场景中的稀疏目标、密集目标与细长目标分割
- 光照变化、运动模糊、遮挡、背景复杂条件下的泛化能力提升

### 1.2 交付物

- 可执行的数据整理规范
- 可执行的训练目录结构
- 可执行的微调配置拆分方案
- SAM3 低空遥感适配的模块冻结与训练策略
- LoRA 微调方案与参数建议
- 训练、验证、对比实验、上线评估全流程手册
- 风险清单与排障清单

### 1.3 本项目聚焦范围

- 以 SAM3 现有训练框架为基础开展领域微调，不从零预训练
- 以图像场景为主，视频时序场景作为二期扩展
- 重点解决低空遥感中的小目标、倾斜视角、背景干扰强、目标尺度跨度大等问题

## 2. 低空遥感场景痛点与改造原则

### 2.1 核心痛点

- 小目标像素占比低，直接缩放到 1008 输入后易被主干网络吞没
- 倾斜视角导致目标外观与自然图像差异大，边框和掩码形状畸变明显
- 同类目标密集分布，如车辆、人员、设备、杆塔附件，容易漏检和粘连
- 背景纹理复杂，如屋顶、道路、植被、水体、阴影对目标响应干扰大
- 目标长宽比极端，如电线、杆塔、船只、跑道设施等，常规随机缩放会破坏结构
- 标注成本高，通常数据量中小规模，必须优先考虑参数高效微调

### 2.2 改造原则

- 先做参数高效微调，再做局部解冻，避免小数据全量训练导致灾难性遗忘
- 训练主目标不是“把所有模块都调一遍”，而是优先调跨模态融合、检测解码、分割头、几何提示编码相关模块
- 数据侧采用切片、重采样、困难样本挖掘，提升小目标有效像素密度
- 模型侧采用两阶段策略：第一阶段 LoRA，第二阶段选择性全量微调
- 评估侧必须按目标尺度分桶，而不是只看一个总 mAP

## 3. 基于当前仓库的技术落点

当前仓库中已经具备可直接利用的训练入口与配置体系。

- 训练入口：`sam3/train/train.py`
- 训练器：`sam3/train/trainer.py`
- 图像微调配置参考：`sam3/train/configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml`
- 评估配置参考：`sam3/train/configs/roboflow_v100/roboflow_v100_eval.yaml`
- 模型构造入口：`sam3/model_builder.py`

从 `sam3/model_builder.py` 可以看出，SAM3 图像模型主要包含如下模块：

- `backbone.vision_backbone`：视觉主干，ViT + neck
- `backbone.language_backbone`：文本编码器
- `encoder`：视觉-语言融合编码器
- `decoder`：检测/查询解码器
- `segmentation_head`：分割头
- `input_geometry_encoder`：几何提示编码器
- `dot_product_scorer`：文本-视觉匹配打分相关模块

这意味着工程上完全可以将微调拆成“冻结主干 + 微调融合层/解码层/分割头”，并进一步在这些模块上加 LoRA。

## 4. 项目目录结构

建议在项目根目录建立如下结构：

```text
SAM3_finetune/
├── README.md
├── docs/
│   ├── 01_需求与范围.md
│   ├── 02_数据规范.md
│   ├── 03_训练方案.md
│   ├── 04_评估方案.md
│   └── 05_上线与回归方案.md
├── datasets/
│   ├── raw/
│   │   ├── images/
│   │   └── labels/
│   ├── processed/
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── annotations/
│   │   ├── val/
│   │   │   ├── images/
│   │   │   └── annotations/
│   │   └── test/
│   │       ├── images/
│   │       └── annotations/
│   ├── tiles/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── meta/
│       ├── class_names.txt
│       ├── splits.yaml
│       └── dataset_stats.json
├── configs/
│   ├── base.yaml
│   ├── data/
│   │   ├── drone_det_bbox.yaml
│   │   └── drone_det_seg.yaml
│   ├── model/
│   │   ├── sam3_lora_stage1.yaml
│   │   ├── sam3_partial_ft_stage2.yaml
│   │   └── sam3_full_ft_baseline.yaml
│   ├── optim/
│   │   ├── adamw_lora.yaml
│   │   └── adamw_partial_ft.yaml
│   └── eval/
│       ├── eval_bbox.yaml
│       └── eval_seg.yaml
├── scripts/
│   ├── prepare_coco_from_labelme.py
│   ├── tile_images.py
│   ├── build_train_val_test.py
│   ├── train_stage1_lora.sh
│   ├── train_stage2_partial_ft.sh
│   ├── eval.sh
│   └── analyze_small_object_metrics.py
├── experiments/
│   ├── stage1_lora/
│   ├── stage2_partial_ft/
│   └── ablations/
└── outputs/
    ├── checkpoints/
    ├── tensorboard/
    ├── logs/
    ├── predictions/
    └── reports/
```

## 5. 数据集格式设计

### 5.1 推荐主格式

推荐统一采用 COCO 格式，原因如下：

- 当前 SAM3 训练配置直接兼容 COCO JSON
- 便于同时支持 bbox 与 segmentation
- 便于后续和 MMDetection、Detectron2、YOLO 系列共享标注资产

### 5.2 目录规范

```text
datasets/processed/
├── train/
│   ├── images/
│   │   ├── 000001.jpg
│   │   ├── 000002.jpg
│   │   └── ...
│   └── annotations/
│       └── instances_train.json
├── val/
│   ├── images/
│   └── annotations/
│       └── instances_val.json
└── test/
    ├── images/
    └── annotations/
        └── instances_test.json
```

### 5.3 COCO JSON 最低字段要求

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "000001.jpg",
      "width": 1920,
      "height": 1080
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [100, 120, 40, 32],
      "area": 1280,
      "iscrowd": 0,
      "segmentation": [[100,120,140,120,140,152,100,152]]
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "person"
    }
  ]
}
```

### 5.4 低空遥感场景的额外字段建议

建议额外维护一份 `dataset_stats.json`，记录：

- 类别样本数
- 小目标占比
- 平均目标面积
- 宽高比分布
- 倾斜视角来源比例
- 海拔高度分桶
- 光照时间段分布

建议为每张图额外维护元数据表：

- `flight_altitude`
- `camera_pitch`
- `camera_yaw`
- `scene_type`
- `weather`
- `time_of_day`

这些字段不一定直接喂给模型，但必须用于数据切分、误差分析和回归测试。

## 6. 数据准备实施细则

### 6.1 数据采集与抽样原则

- 训练集必须覆盖不同高度、不同俯仰角、不同天气、不同地表材质
- 验证集不能只从同一批次视频中截帧，必须按航线、日期、设备分组划分
- 同一视频连续帧不可同时进入 train 和 val，防止泄漏
- 小目标类别优先过采样

### 6.2 切片策略

低空遥感必须做切片，否则小目标进入 1008 输入后像素不足。

建议策略：

- 原图分辨率大于 2000 的样本，一律切片
- 切片大小优先测试 1024、1280、1536 三档
- 重叠率建议 20% 到 30%
- 对超小目标密集区采用更高重叠率 35%
- 对于细长结构目标，避免使用纯正方形裁切，允许横向长条切片作为增强版本

建议保留两套数据：

- `processed/`：原图尺度训练集
- `tiles/`：切片尺度训练集

训练时采用混合采样：

- 70% 切片图
- 30% 原图缩放图

### 6.3 标注规范

- bbox 标注应紧贴目标，不包含大面积背景
- seg 标注优先保留真实轮廓，尤其是旋转设备、车辆、杆塔附件
- 遮挡目标如可辨识则标注可见部分
- 极小目标低于 4x4 像素时不建议做 mask 精细标注，可只保留 bbox

### 6.4 数据增强建议

低空遥感不建议盲目套用自然图像增强。

建议保留：

- 多尺度缩放
- 轻量颜色扰动
- 亮度/对比度变化
- 轻微模糊
- 随机裁剪与 pad
- 轻微旋转

谨慎使用：

- 大角度旋转，可能破坏真实飞行姿态分布
- 重度 Mosaic，容易破坏小目标上下文
- 强 CutMix，容易破坏真实目标边界

额外建议增强：

- 仿阴影增强
- 仿云雾增强
- JPEG 压缩增强
- 轻度运动模糊增强

## 7. 微调总体路线

建议采用三阶段路线，而不是一开始就全量训练。

### 7.1 阶段划分

#### 阶段 A：零样本与原权重基线验证

目标：先确认原始 SAM3 在目标域的真实下限。

- 不训练，只跑验证集
- 统计小目标 AP、Recall、误检类型
- 输出误差样例集

#### 阶段 B：LoRA 参数高效微调

目标：在小数据场景下快速适配领域特征，控制显存与训练风险。

- 冻结大部分 backbone
- 在视觉-语言融合层、decoder、seg head 关键线性层加入 LoRA
- 先训练 10 到 20 epoch

#### 阶段 C：局部解冻微调

目标：在 LoRA 收敛后，解冻少量高层视觉主干和 neck，进一步提升上限。

- 保留 LoRA
- 解冻视觉主干最后 4 到 8 个 block
- 解冻 neck、encoder、decoder、segmentation head
- 用更小学习率做 10 到 20 epoch 精修

## 8. 微调架构设计

这一部分是项目核心，必须明确每个模块的处理方式。

### 8.1 SAM3 模块拆分

基于当前仓库，建议拆分如下：

#### 1. 视觉主干

- 模块路径：`backbone.vision_backbone.trunk`
- 作用：提取高层视觉特征
- 特点：参数量最大，领域泛化强，但小数据场景下全量训练风险高

#### 2. Neck / 多尺度特征整合

- 模块路径：`backbone.vision_backbone`
- 作用：将主干输出变换到检测和分割头使用的多尺度特征空间
- 特点：对低空遥感小目标极其关键

#### 3. 文本编码器

- 模块路径：`backbone.language_backbone`
- 作用：文本提示编码
- 特点：若类别语义不复杂，通常无需大改

#### 4. 跨模态融合编码器

- 模块路径：`encoder`
- 作用：融合视觉与文本特征
- 特点：决定 SAM3 是否能正确把“低空遥感中的 person / vehicle / tower / ship”与视觉区域对应起来

#### 5. 解码器

- 模块路径：`decoder`
- 作用：查询解码、框预测、目标存在性判断
- 特点：是低空遥感域适配最应该训练的核心模块之一

#### 6. 分割头

- 模块路径：`segmentation_head`
- 作用：输出 mask
- 特点：对倾斜视角目标轮廓恢复很关键

#### 7. 几何提示编码器

- 模块路径：`input_geometry_encoder`
- 作用：处理点、框等几何提示
- 特点：如项目会结合交互式标注修正，该模块应纳入微调

#### 8. 打分模块

- 模块路径：`dot_product_scorer`
- 作用：文本-视觉匹配打分
- 特点：对遥感术语、细粒度目标区分有帮助

### 8.2 推荐冻结策略

#### 方案 1：LoRA 优先方案，推荐首选

冻结：

- `backbone.vision_backbone.trunk` 全冻结
- `backbone.language_backbone` 全冻结

训练：

- `backbone.vision_backbone` 中 neck 部分
- `encoder`
- `decoder`
- `segmentation_head`
- `input_geometry_encoder`
- `dot_product_scorer`
- 上述模块内 attention / FFN 线性层加 LoRA

适用场景：

- 数据量 3k 到 50k 图
- GPU 资源有限
- 项目周期短，要求快速出结果

#### 方案 2：两阶段局部解冻方案，推荐最终交付版本

阶段 1：与方案 1 相同，先做 LoRA

阶段 2：在阶段 1 最优权重基础上继续训练，新增解冻：

- `backbone.vision_backbone.trunk.blocks.24-31` 或最后 8 个 block
- `backbone.vision_backbone` neck 全解冻

继续保持冻结：

- patch embedding
- 视觉主干前 24 个 block
- 文本编码器大部分参数

适用场景：

- 数据质量较高
- 目标域与自然图像差异大
- 对最终精度要求高于训练成本

#### 方案 3：全量微调，仅作对照组

训练：

- 全模型训练

风险：

- 显存占用大
- 小数据下容易过拟合
- 模型遗忘原有泛化能力

结论：

- 只建议作为对照实验，不建议作为主方案

## 9. 具体微调方法：LoRA 实施细则

### 9.1 LoRA 使用原则

低空遥感项目通常不缺推理速度，缺的是数据和稳定性。因此建议优先采用 LoRA，原因如下：

- 参数更新量小
- 训练更稳
- 容易做多版本管理
- 可以按模块增量迭代
- 便于后续多任务合并

### 9.2 LoRA 插入位置

优先在以下模块中所有 attention 与 FFN 的线性层插入 LoRA：

- `encoder` 内 self-attention 的 `q_proj`、`k_proj`、`v_proj`、`out_proj`
- `encoder` 内 cross-attention 的 `q_proj`、`k_proj`、`v_proj`、`out_proj`
- `decoder` 内 cross-attention 相关线性层
- `decoder` 内 FFN 的线性层
- `segmentation_head` 中 cross-attend prompt 相关线性层
- `input_geometry_encoder` 中 attention 相关线性层
- `dot_product_scorer.prompt_mlp`

如果仓库中的 `MultiheadAttentionWrapper` 没有拆成显式 `q_proj/k_proj/v_proj`，则可直接对内部 `nn.Linear` 层统一打 LoRA。

### 9.3 LoRA 参数建议

建议默认参数如下：

- `r = 16`
- `lora_alpha = 32`
- `lora_dropout = 0.05`
- bias 训练策略：`none`
- target modules：所有 attention 投影层 + decoder FFN 第一层/第二层

小数据更稳版本：

- `r = 8`
- `lora_alpha = 16`
- `lora_dropout = 0.1`

大数据冲指标版本：

- `r = 32`
- `lora_alpha = 64`
- `lora_dropout = 0.05`

### 9.4 低空遥感推荐的 LoRA 训练组合

#### 组合 A：最稳健起步版

- LoRA on `encoder`
- LoRA on `decoder`
- LoRA on `segmentation_head`
- neck 全量训练
- 其余冻结

#### 组合 B：对小目标更敏感的版本

- 组合 A 全部保留
- 再增加 `input_geometry_encoder` LoRA
- 将 `dot_product_scorer` 改为可训练

#### 组合 C：对语义类别复杂场景

- 组合 B 全部保留
- 文本编码器最后 2 层解冻或加 LoRA

### 9.5 LoRA 工程接入步骤

当前仓库没有现成 LoRA 开关，因此建议按以下方式接入：

1. 新增 `sam3/train/lora_utils.py`
2. 实现 `inject_lora(model, target_patterns, r, alpha, dropout)`
3. 在 `trainer._setup_components()` 或 model build 后调用注入函数
4. 打印 trainable parameters 数量
5. 校验冻结参数是否被正确冻结

建议实现逻辑：

- 遍历 `model.named_modules()`
- 命中目标模块路径后，若模块为 `nn.Linear`，替换为带 LoRA 的线性层包装器
- 原始权重 `requires_grad = False`
- LoRA A/B 矩阵 `requires_grad = True`

### 9.6 LoRA 训练时学习率建议

- LoRA 层：`1e-4` 到 `3e-4`
- neck/decoder/segmentation head 全量可训练层：`5e-5` 到 `1e-4`
- 部分解冻的 vision backbone 高层：`1e-5` 到 `3e-5`
- language backbone：`5e-6` 到 `1e-5`

推荐默认：

- LoRA 层：`2e-4`
- neck + decoder + encoder + seg head：`8e-5`
- backbone 高层：第二阶段再开，`1e-5`

## 10. 具体训练方案

### 10.1 训练阶段划分

#### Stage 0：基线评估

- 使用原始权重直接跑 val
- 输出 bbox AP、mask AP、small AP、Recall
- 按场景分组：城区、道路、园区、水域、工地

#### Stage 1：LoRA 微调

- 输入：切片数据 + 原图混合
- Epoch：12 到 20
- Batch size：单卡 1 到 2
- Gradient accumulation：4 到 8
- 优先关注 small AP 与 Recall

#### Stage 2：部分解冻精修

- 载入 Stage 1 best checkpoint
- 解冻视觉主干最后 4 到 8 个 block
- 学习率整体降低 3 到 5 倍
- Epoch：8 到 15

#### Stage 3：针对问题样本做困难样本再训练

- 收集误检/漏检样本
- 提高这些样本采样权重
- 再精修 3 到 5 epoch

### 10.2 Batch 与分辨率建议

以 24GB 显存为例：

- 1008 输入，batch size 1，gradient accumulation 4
- 若采用 LoRA，可适当增加到 batch size 2
- 对超小目标任务，优先保持分辨率，不优先增大 batch

### 10.3 推荐超参数

```yaml
resolution: 1008
train_batch_size: 1
gradient_accumulation_steps: 4
max_epochs: 16
warmup_epochs: 1
weight_decay: 0.05
amp: bfloat16
clip_grad_norm: 0.1
```

## 11. 面向低空遥感的配置调整建议

### 11.1 Query 数量

低空遥感密集目标较多，建议适当提高 query 容量：

- 默认 200 可作为起点
- 对密集车辆/人员场景可试 300

### 11.2 Loss 侧调整

对小目标建议：

- 提升 bbox 与 giou loss 权重稳定性
- 若启用分割，适当抬高 `loss_mask` 与 `loss_dice`
- 对 presence loss 不能关，小目标是否存在的判定本身就是痛点

### 11.3 采样策略

- 对含小目标图像提升采样概率
- 对纯背景图保留 10% 到 20%，防止误检激增
- 每轮训练至少保证 30% 样本来自困难场景

## 12. 针对小目标与倾斜视角的专项措施

### 12.1 小目标专项

- 强制切片
- 统计小目标阈值，例如面积小于 32x32 计为小目标
- 训练中按面积分桶采样
- 验证中单独输出 `AP_small`
- 推理时可增加多尺度测试或 tile inference

### 12.2 倾斜视角专项

- 数据中必须覆盖多种 pitch 角
- 增加轻量旋转与仿射增强
- 优先微调 neck、encoder、decoder，而非一开始就改 backbone
- 如目标姿态变化极大，第二阶段应解冻高层视觉块

### 12.3 细长目标专项

- 保留 mask 训练，不只做 bbox
- 增加长宽比增强分析
- 评估中单独统计细长目标 recall

## 13. 训练命令模板

### 13.1 基线训练命令

```bash
cd /home/gongchuanjie/work/SAM3_reproduce/sam3
conda activate sam3
python sam3/train/train.py \
  -c configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml \
  --use-cluster 0 \
  --num-gpus 1
```

### 13.2 建议的项目内执行脚本

```bash
bash scripts/train_stage1_lora.sh
bash scripts/train_stage2_partial_ft.sh
bash scripts/eval.sh
```

### 13.3 训练脚本建议职责

`train_stage1_lora.sh`：

- 指向 LoRA 配置
- 输出目录为 `experiments/stage1_lora`

`train_stage2_partial_ft.sh`：

- 载入 Stage 1 最优 checkpoint
- 解冻高层 backbone
- 输出目录为 `experiments/stage2_partial_ft`

## 14. 评估体系

### 14.1 必须统计的指标

- mAP bbox
- mAP mask
- AP50
- Recall
- `AP_small`
- `AR_small`
- 各类别 PR 曲线
- 各场景分桶指标

### 14.2 必须输出的分析报表

- 小目标漏检 Top 100
- 倾斜视角误检 Top 100
- 密集场景粘连案例
- 长条目标断裂案例
- 不同海拔高度下性能曲线

### 14.3 回归测试集建议

建立固定回归集，不低于 500 张，覆盖：

- 小目标密集
- 夜间/黄昏
- 水体反光
- 阴影遮挡
- 强倾斜角
- 模糊帧

## 15. 上线前工程要求

### 15.1 模型版本管理

- 每个 checkpoint 要带配置快照
- 记录 trainable modules
- 记录 LoRA 参数
- 记录数据版本号
- 记录评估结果摘要

### 15.2 推理侧建议

- 支持大图切片推理
- 支持 merge NMS 或 mask merge
- 支持按置信度阈值、面积阈值过滤
- 支持类别白名单

### 15.3 上线准入阈值

建议设立最低准入条件：

- `AP_small` 较基线提升不少于 8%
- 关键类别 Recall 提升不少于 5%
- 单张推理时间控制在业务阈值内
- 回归集无明显灾难性退化

## 16. 风险与排障

### 16.1 常见风险

- 小目标仍然无提升：优先检查切片策略，而不是先改模型
- 模型只会框不会 mask：检查是否启用 segmentation loss
- 训练发散：优先降低 LoRA 学习率与 backbone 学习率
- 误检激增：增加背景负样本比例
- 类别混淆：检查文本 prompt 与类别命名是否规范

### 16.2 典型排障顺序

1. 检查数据切分是否泄漏
2. 检查类别 ID 与名称映射是否一致
3. 检查 bbox / seg 标注是否越界
4. 检查 trainable parameters 是否符合预期
5. 检查 LoRA 是否真的注入成功
6. 检查小目标样本占比与采样权重
7. 检查验证集是否覆盖倾斜视角

## 17. 建议执行计划

### 第 1 周

- 完成数据清洗、切片、COCO 化
- 跑 SAM3 零样本基线
- 输出误差分析报告

### 第 2 周

- 接入 LoRA
- 跑 Stage 1 微调
- 确定最佳 target modules 组合

### 第 3 周

- 跑 Stage 2 局部解冻精修
- 做小目标专项 ablation

### 第 4 周

- 固化最佳配置
- 导出推理版本
- 完成上线前回归测试

## 18. 最终推荐方案

对于低空遥感项目，推荐默认采用如下主方案：

- 数据：原图 + 切片混合训练
- 训练阶段：LoRA 两阶段微调
- 冻结：视觉主干前 24 个 block + 文本编码器
- 训练：neck、encoder、decoder、segmentation head、dot product scorer
- LoRA 插入：encoder + decoder + segmentation head attention / FFN
- LoRA 参数：`r=16`、`alpha=32`、`dropout=0.05`
- 第二阶段解冻：视觉主干最后 8 个 block
- 评价重点：`AP_small`、Recall、困难场景稳定性

这套方案在工程上最平衡，兼顾了小数据条件下的稳定性、资源成本与最终效果上限。

## 19. 执行清单

项目启动时，团队必须逐项确认：

- 数据是否已切片并完成 COCO 化
- 类别定义是否稳定
- 基线结果是否已留档
- LoRA 注入模块名单是否确认
- 冻结/解冻策略是否明确
- 训练输出目录是否规范
- 验证指标是否包含小目标专项指标
- 回归集是否已建立
- 上线阈值是否已确认

只要以上清单没有全部打勾，不建议进入正式训练周期。