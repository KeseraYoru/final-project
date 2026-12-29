# 项目四：NumPy 图文编码与检索（OpenCLIP ViT-B/32 复现）

用纯 NumPy 复现微调后 OpenCLIP ViT-B/32 的**图像编码器、文本编码器、余弦相似度与对称对比损失**，并基于预先编码的图库特征完成两种检索：

- **文字搜图**：输入英文描述（如 `a panda`），返回图库中最相似的图片；
- **图片搜文**：输入本地图片，返回图库中已有的 caption / headline（检索已有文本，不是生成）。

学生包中 9 组 TODO、45 处步骤空位已全部补全（共新增 52 行代码），`python -B test.py --check` 全部通过：图像/文本特征与教师 FP32 参考的最大绝对误差分别为 **2.76e-07** 和 **1.94e-07**，10 个精选案例 **10/10** 命中。

仓库地址：<https://github.com/KeseraYoru/final-project>

## 实测结果

```text
$ python -B test.py --check
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942470711656e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

| 指标 | 实测值 |
|---|---|
| 分词 tokens 与参考 | 完全相等（`[10,77]` int64） |
| 图像特征最大绝对误差 | 2.7567e-07 |
| 文本特征最大绝对误差 | 1.9372e-07 |
| 图→文 / 文→图 / 对称损失 | 1.2266e-05 / 1.3578e-05 / **1.2922e-05** |
| 配对余弦相似度（对角线） | 0.7432 ～ 0.8119 |
| 特征 L2 范数 | 0.9999999 ～ 1.0 |
| 模型规模 | 151,277,313 个参数（约 151.28M，float32 约 577 MB） |
| 推理速度（CPU 实测） | 单图 / 单句文本编码约 0.39 s |

与课件真实分数互证：`a panda` 搜图 Top-3 为 0.7133 / 0.5523 / 0.5419（课件 0.713 / 0.552 / 0.542）；熊猫图搜文 Top-3 为 0.8119 / 0.5867 / 0.5820（课件 0.812 / 0.587 / 0.582）。

> `demo_data/` 只有 10 张精选演示图和 10 个成功案例，用于代码正确性核对，**不代表全量数据集准确率**。教师端网页演示使用 20,000 张图片 / 100,000 条 caption 的图库，算法与此处完全同源。

## 快速运行

环境：Python 3.9+（实测 3.14.3），NumPy ≥ 1.24，Pillow ≥ 10（实测 NumPy 2.5.4 / Pillow 12.3.0）；无需 GPU、无需联网。

```bash
python -m pip install -r requirements.txt
```

**权重说明**：`openclip.npz` 约 585 MB，按课程要求不重复提交到仓库。运行时请从课程发放的 `project4-multimodal-student/` 目录把 `openclip.npz` 复制到本目录（与 `clip.py` 同级），然后执行：

```bash
# 1. 数值参考 + 10 个检索案例检查（约 9 秒）
python -B test.py --check

# 2. 文字搜图：打印最相似图片的路径
python -B test.py --text "a panda"

# 3. 图片搜文：打印最相似记录的 caption 与 headline
python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg

# 4. 连续交互（输入 q 退出；q 之外，text: / image: 前缀可强制指定类型）
python -B test.py

# 5. 导出结果到目录（按查询类型分 text/ image/ 子目录，写 01.jpg、01.txt、results.json）
python -B test.py --text "a panda" --output results
```

预期输出：`--check` 输出 12 行 PASS 并以退出码 0 结束；`--text "a panda"` 打印熊猫图片路径；`--image ...` 打印 `caption: A panda relaxing at the Chengdu Research Base of Giant Panda Breeding.` 与 `headline: In Chengdu, Finding Peace in Parks and Heat in Cuisine`。

> 学生包演示图库只有 10 张图，库中没有的物体（如 bicycle、basketball player）只会返回 10 张中相对最接近的一张，这属于候选库限制，不是代码错误。

## 目录结构

```text
.
├── README.md
├── requirements.txt
├── clip.py                 # CLIP 模型封装：similarity（TODO-08）、contrastive_loss（TODO-09）、rank
├── image_encoder.py        # 图像塔：patchify / attention / block / embed / ImageEncoder（TODO-01~06）
├── text_encoder.py         # 文本塔：12 层因果编码 + EOT 池化 + 投影（TODO-07）
├── preprocess_image.py     # 图像预处理（已提供）：短边 224 双三次缩放 + 中心裁剪 + 标准化
├── preprocess_text.py      # 文本预处理（已提供）：49,408 词表 byte-level BPE，77 上下文，SOT/EOT/PAD
├── helpers.py              # 数值辅助原语（已提供）
├── test.py                 # 命令行入口：--check / --text / --image / --interactive / --output
├── demo_data/              # 10 张演示图、cases.json、教师参考 reference.npz、原始记录 data.csv
├── report.pdf              # 实验报告（5 页，SZU 模板，Overleaf / XeLaTeX 编译）
├── overleaf/               # 报告 LaTeX 源码（可直接上传 Overleaf）
│   ├── main.tex            # 报告主文件（图 1 为 TikZ 绘制的双塔数据流）
│   ├── figs/evidence.png   # 图 2：实测得分分布与 10 案例 Top-1/Top-2 分差
│   └── README.md           # Overleaf 编译说明与报告结构
└── docs/
    ├── P4-code-walkthrough-and-interview-guide.pdf   # 55 页：新增代码逐行详解 + 面试教学手册
    ├── P4-code-walkthrough-and-interview-guide.docx  # 同内容 Word 版
    ├── P4-code-walkthrough-and-interview-guide.md    # 同内容 Markdown 源
    └── added-code.diff                               # 相对学生骨架的新增代码 diff（+52 / −45）
```

仓库**不包含**：`openclip.npz`（权重，约 585 MB，课程要求不重交）、根目录 20,000 条原始 `data.csv`（约 23 MB，演示流程用 `demo_data/` 即可）、`CHECKS.json` / `SOURCE-MANIFEST.json`（课程打包校验元数据）以及 `原文件/` 教师材料。

## 已完成的 TODO

| TODO | 文件 / 方法 | 新增行数 | 内容 |
|---|---|---:|---|
| TODO-01 | `image_encoder.py` / `ImageEncoder.patchify` | 3 | `224×224` 切成 `7×7` 个 `32×32` patch → `[B,49,3072]` |
| TODO-02 | `image_encoder.py` / `MultiHeadAttention.split_heads` | 2 | `[B,L,D] → [B,L,H,64] → [B,H,L,64]` |
| TODO-03 | `image_encoder.py` / `MultiHeadAttention.__call__` | 11 | QKV 投影、缩放点积、因果掩码、softmax、加权、拼头、输出投影 |
| TODO-04 | `image_encoder.py` / `TransformerBlock.__call__` | 8 | 两处 LN + 注意力 + 4D MLP/GELU + 两条残差 |
| TODO-05 | `image_encoder.py` / `ImageEncoder.embed` | 3 | patch 投影到 768 维，前拼 CLS，加位置向量 |
| TODO-06 | `image_encoder.py` / `ImageEncoder.__call__` | 8 | 12 层编码 → 取 CLS → post_norm → `visual.proj` → L2 单位化 |
| TODO-07 | `text_encoder.py` / `TextEncoder.__call__` | 10 | 12 层因果编码 → 找首个 EOT(49407) → 取向量 → `text_projection` |
| TODO-08 | `clip.py` / `CLIP.similarity` | 1 | `[N,512] @ [512,M] → [N,M]` 余弦相似度矩阵 |
| TODO-09 | `clip.py` / `CLIP.contrastive_loss` | 6 | 图→文与文→图两方向交叉熵，减最大值稳定，`exp(logit_scale)≈100` |
| **合计** | | **52** | 45 处步骤空位（两处 `for` 循环占多行） |

## 实验报告（Overleaf 模板）

- 编译产物：根目录 `report.pdf`（共 5 页：封面、3 页正文、批阅页，基于深圳大学实验报告模板）
- 源码目录：`overleaf/`，在 Overleaf 新建项目后上传整个目录，**Compiler 选择 XeLaTeX** 即可重新编译
- 报告结构：Objectives → Overview（图 1 双塔数据流，TikZ）→ Implementations（注意力、因果编码与 EOT 池化关键代码、权重方向与对称损失）→ Results（实测表与图 2 证据）→ Discussion
- 模板仓库：<https://github.com/ChaoFan996/Experiment-Report-Template-SZU>（原作者 Chao Fan、Kewei Ou）

## 文档：逐行详解与面试手册

`docs/P4-code-walkthrough-and-interview-guide.pdf`（55 页，另有 `.docx` / `.md`）包含：

1. 项目速查卡与实测数字；
2. 教师端网页演示视频（文字搜图 / 本地上传图搜文）与代码的逐项对应；
3. 12 个零基础概念的教学比喻（向量、余弦、注意力、LayerNorm、因果掩码等）；
4. **9 组 TODO、52 行新增代码逐行讲解**：每行给出作用、教学讲法、为什么、易错点；每组附「30 秒讲法」与高频追问；
5. 与课件分数的互证、10 个案例的 Top-1/Top-2 分差、现场演示 SOP 与排错表；
6. 36 题面试题库、30 条常见错误对照表、一页速记卡、提交材料清单；
7. 附录：52 行新增代码总清单、权重键名与形状、一键复现命令。

## 备注

- 只填写了 `image_encoder.py`、`text_encoder.py`、`clip.py` 中标记 `TODO-*` 的步骤；预处理、已提供的结构、参数与 `demo_data/` 参考数据保持原样。
- `openclip.npz` 的 `visual.proj`（`[768,512]`）和 `text_projection`（`[512,512]`）是 `[in,out]` 存储，直接相乘不转置；`qkv`/`fc` 等线性层权重是 `[out,in]`，必须 `.T`。
- 若把本仓库重新克隆，只需放入 `openclip.npz` 即可完整复现上述结果。
