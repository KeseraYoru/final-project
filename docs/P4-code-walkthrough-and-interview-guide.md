# 项目四：NumPy 图文编码与检索 —— 新增代码逐行详解与面试教学手册

> **适用范围**：课程项目四（P4）学生包 `project4-multimodal-student`，对应 PPT《04-Final-Multimodal-Retrieval》与网页演示视频《NumPy CLIP · 图文检索》。
>
> **配套代码**：本手册所有行号均指交付目录 `project4-multimodal/` 中**已补全**的 `image_encoder.py`、`text_encoder.py`、`clip.py`；`原文件/project4-multimodal-student/` 保持原样未动。
>
> **一句话定位**：老师给了一套已经微调好的 OpenCLIP ViT-B/32 权重，我们用纯 NumPy 把「图片 → 512 维向量」「文字 → 512 维向量」「两向量算相似度 / 算训练损失」这三件事写出来，再按相似度排序做图文互搜。全项目 9 组 TODO、45 处步骤空位，最终只新增 **52 行**代码。

---

## 0. 先看这张「速查卡」

| 项目 | 内容 |
|---|---|
| 模型 | 真实微调过的 OpenCLIP ViT-B/32（双塔结构：图像塔 + 文本塔） |
| 参数量 / 体积 | 302 个参数张量，共 151,277,313 个数（约 151.28M），float32 约 577 MB |
| 输入 → 输出 | 图像 `[B,3,224,224]` → `[B,512]`；文本 token `[B,77]` → `[B,512]`；都做 L2 单位化 |
| 图像塔 | 224×224 切成 7×7=49 个 32×32 patch，加 1 个 CLS → 50 个 token；宽度 768；12 层；12 头；每头 64 维；MLP 中间 3072 维 |
| 文本塔 | 词表 49,408；上下文 77；宽度 512；12 层；8 头；每头 64 维；MLP 中间 2048 维；因果注意力 |
| 特殊 token | PAD=0，SOT（句首）=49406，EOT（句尾）=49407 |
| 相似度 | 单位向量的点积 = 余弦相似度，范围 [-1,1]，越大越像 |
| 温度 | `logit_scale` = 4.60517…，取 exp 后 ≈ 100.0（把余弦放大 100 倍） |
| 损失函数 | 对称对比损失：图→文交叉熵与文→图交叉熵取平均（CLIP 原始目标） |
| 本机实测 | 10 案例检索 **10/10 PASS**；图像特征最大绝对误差 **2.76e-07**，文本 **1.94e-07**；损失 **1.2922e-05**；模型加载 0.70 s，单张图/单句文本编码约 0.39 s（CPU） |
| 网页演示视频 | 教师端「NumPy CLIP · 图文检索」：20,000 张图 / 100,000 条 caption，支持英文文字搜图与本地上传图片搜相似图与已有英文 caption |
| 学生包演示数据 | 只有 10 张精选图（`demo_data/`），5 个文搜图 + 5 个图搜文案例；算法与网页完全同源，只是候选库小 |

**三条命令（在 `project4-multimodal/` 下执行）**

```bash
python -m pip install -r requirements.txt
python -B test.py --check                        # 对参考 + 10 案例考核
python -B test.py --text "a panda"               # 文搜图：打印最像的图片路径
python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg   # 图搜文：打印 caption 和 headline
python -B test.py                                # 进入连续交互，输入 q 退出
```

本机实际使用项目虚拟环境的解释器：`/Users/mac/WorkBuddy/numpy实验/venv/bin/python`（Python 3.14，NumPy 2.5.4，Pillow）。命令前加 `-B` 是为了不生成 `__pycache__`，与课程要求一致。

---

## 1. 这份手册怎么用

面试/答辩时间通常只有几分钟到十几分钟，建议分三遍看：

1. **第一遍（30 分钟，理解）**：读第 2 章「网页演示和代码怎么对上」+ 第 3 章「零基础概念课」+ 第 4 章逐行详解。每个 TODO 先看「一句话目标」和「形状流」，再看逐行表。
2. **第二遍（10 分钟，开口练）**：只看每组 TODO 的「30 秒讲法」和「高频追问」。合上文档，对着空白纸默写 9 组代码（52 行），再对照附录 A 检查。
3. **第三遍（3 分钟，上台前）**：看第 9 章「一页速记卡」和第 5 章「实测数字」。老师问「你怎么证明自己写对了」，直接报数字并跑 `--check`。

每行新增代码都按统一格式讲四件事：

- **作用**：这行在算什么（含输入输出形状）；
- **教学**：用生活比喻怎么讲给同学/老师听；
- **为什么**：不这么写会怎样（数学或工程原因）；
- **易错**：最常见的写错方式和后果。

---

## 2. 项目全景：网页演示、PPT 和代码是怎么对上的

### 2.1 先看 PPT 的核心思想

PPT 用一页讲清了整个应用：

- 输入框输入 `a panda`，或者上传一张照片；
- 数据库里每一行存 4 个字段：图片路径 `img`、原始文本 `text`（caption + headline）、图像特征 `img_feature`（512 个数）、文本特征 `text_feature`（512 个数）；
- 文字搜图：用**文本编码器**把查询词变成 512 维向量，与每一行的 `img_feature` 做点积，分数高的排前面，返回那一行的图片；
- 图片搜文：用**图像编码器**把上传图片变成 512 维向量，与每一行的 `text_feature` 做点积，返回那一行**已经存好的**原始 caption/headline——注意这是「检索」，不是「生成」，模型不会写新句子；
- 两个编码器是**配套训练**的，所以图片向量和文字向量可以放在同一个 512 维空间里比较。

PPT 备注里的真实数字：`a panda` 搜图，第 08 行（熊猫）得 0.713，第 05 行（鸟群）0.552，第 07 行（老爷车）0.542；用熊猫图搜文，第 08 行得 0.812，第 02 行（冰淇淋）0.587，第 10 行 0.582。**我们补全后的代码算出来的结果与 PPT 完全吻合**（见 5.4 节，0.7133 / 0.5523 / 0.5419 与 0.8119 / 0.5867 / 0.5820）。

### 2.2 网页演示视频逐项拆解

视频里打开的是教师端的网页 `http://127.0.0.1:8765`，标题「NumPy CLIP · 图文检索」，副标题「输入英文或上传图片，看看模型在图库中找到了什么。」把界面上每个元素对应到代码：

| 网页上的东西 | 视频里看到的内容 | 对应哪段代码 |
|---|---|---|
| 右上角模式标签 | 「教师模式 · 20,000 张图片 · 100,000 条 caption」 | 图库规模：预先算好并保存的 `img_feature`（20,000×512）和 `text_feature`（100,000×512）。学生包只带 10 条演示记录 |
| 左侧「试一试」切换 | 「英文文字」/「上传图片」两个标签页 | 分别走 `encode_text` 和 `encode_image` 两条入口 |
| 文字输入框 | `a dog playing on the beach` | 先过 `PreprocessText`（BPE 分词），再过 `TextEncoder` |
| 示例提示 | `What can people use to travel on water?`，以及「海边的狗」「街道上的红色巴士」「水上交通工具」 | 提示用户用英文自然语言描述；模型词表是英文 BPE，中文只能按字节切分，效果不可靠 |
| 「每类显示结果数」 | 下拉框 5 | 对应 `rank(scores)[:top_k]` |
| 「开始检索」按钮 | 点击后按钮变成「正在推理与检索…」 | 一次请求：编码查询 → 与图库矩阵相乘 → 排序 → 取回原图和原文 |
| 文字查询结果头 | 「文字查询: a dog playing on the beach · 8.99 秒 · 候选库 20,000 张图片 / 100,000 条 caption」 | 8.99 秒是**整个请求的端到端时间**，不是点积的时间（见 2.5） |
| 结果卡片 | 图片 + 序号 #1…#5 + 「余弦相似度 0.3169」+ 英文 caption + 来源/许可 | 分数就是 `similarity` 的输出；caption 是图库里原本存的文字，不是模型生成的 |
| 结果排序说明 | 「按相似度排序」 | `rank()` 按分数从大到小排 |
| 上传图片区域 | 「选择图片，或拖到这里」，「PNG / JPG 等图片，最大 8 MB」，「可以上传自己的新图片，无需先放入图库」 | 本地图片直接过 `PreprocessImage` → `ImageEncoder`，不需要先入图库 |
| 图片查询结果 | 「图片查询: Screenshot …png · 2.22 秒」，5 张相似图片和它们的 caption，分数 0.5748、0.5689、0.5668、0.5657、0.5632 | 用上传图的图像向量与图库中 100,000 条 `text_feature`（或图片特征）比较，返回相近条目；同样只展示**已有**英文 caption |
| 左栏底部模型说明 | 「模型: 真实预训练 OpenCLIP ViT-B/32 · 推理: NumPy · CPU · 输出是图库图片与已有英文 caption 的检索结果，余弦相似度表示匹配程度，不表示成功率。」 | 这就是本项目的定位：不训练、不生成，纯 NumPy 推理 + 检索 |
| 页脚 | 「本机运行 · 上传图片在本地处理，查询结束后删除临时文件」 | 全部离线，本机计算 |

**评委可能问：「视频里网页的代码在哪？」** 回答：网页是教师端的演示前端（视频里老师电脑的 `teacher/web` 目录），学生包没有附带网页代码；学生包提供的是网页背后的模型核心 `clip.py` / `image_encoder.py` / `text_encoder.py` 以及命令行版 `test.py`。网页里的一次检索，本质上就是 `test.py` 中 `text_to_image` / `image_to_text` 做的那几行：编码 → `similarity` → `rank` → 取回原始记录。

### 2.3 一次「文字搜图」的完整数据流

```
输入："a panda"（任意英文句子）
  │  PreprocessText.__call__ → encode（已提供）
  │  小写、去多余空格、BPE 切分 → token id 序列
  ▼
tokens: int64 [1, 77]      例：[49406, 320, 12952, 49407, 0, 0, ...]
  │  TextEncoder.__call__（本题 TODO-07 补全）
  │  embedding 查表 + 位置向量 → 12 层因果 Transformer → ln_final → 取第一个 EOT 位置 → text_projection → L2 单位化
  ▼
text_vec: float32 [1, 512]
  │  CLIP.similarity（本题 TODO-08 补全）：images [N,512] @ texts.T [512,1]
  ▼
scores: float32 [N,1]     图库每张图与这句话的余弦相似度
  │  取 [:, 0] 得到 [N]；CLIP.rank 降序排序
  ▼
top 索引 → 查 gallery 记录 → 返回图片路径（以及 caption、headline、url）
```

### 2.4 一次「图片搜文」的完整数据流

```
输入：本地图片路径（如 dog.jpg）
  │  PreprocessImage.__call__（已提供）
  │  短边缩到 224（双三次插值）→ 中心裁 224×224 → RGB → /255 → 减均值除标准差 → CHW
  ▼
pixels: float32 [1, 3, 224, 224]
  │  ImageEncoder.__call__（本题 TODO-01~06 补全）
  │  patchify 49 块 → 线性投影到 768 → 拼 CLS 得 50 个 token → 加位置 → ln_pre
  │  → 12 层 Transformer（无因果掩码）→ 取第 0 个 CLS → ln_post → visual.proj → L2 单位化
  ▼
img_vec: float32 [1, 512]
  │  CLIP.similarity（TODO-08）：[1,512] @ texts.T [512,M] → [1,M]
  ▼
scores: float32 [M]      图库每条 caption 与这张图的余弦相似度
  │  rank 降序 → 取前 top_k 条记录的 caption、headline、相似度
  ▼
输出：caption / headline（原样取出，不是生成的）
```

### 2.5 为什么网页要 8.99 秒？点积不是只要几毫秒吗？

这是很好的面试加分点。我们在本机实测（CPU，NumPy）：

- 单张图片编码一次约 **0.40 秒**，单句文字编码一次约 **0.39 秒**（12 层 Transformer 的前向计算是大头）；
- 对 20,000 条 512 维特征做一次矩阵乘向量：**约 0.003 秒**（20,000×512 ≈ 1,024 万次乘加，BLAS 很快）；
- 对 20,000 个分数排序（`CLIP.rank` 的 Python 列表排序）：**约 0.008 秒**。

所以 8.99 秒 / 2.22 秒这种差异，主要来自**网页请求的端到端开销**：加载/读取大批特征和文本记录、取回候选图片路径、网络与前端渲染等；真正的「模型算分」只占很小一部分。老师如果问「怎么优化」，可以说：特征预先算好存盘（本项目就是这么做的）、检索阶段只做一次矩阵乘 + Top-K、排序可以用 `np.argpartition`，规模再大可以上近似最近邻（如 FAISS）或向量数据库。

### 2.6 学生包 10 条 vs 教师端 20,000 张 / 100,000 条

- 学生包 `demo_data/` 是「便携发放包」：10 张精选图片、10 条完整记录（`cases.json`）、教师 FP32 参考特征（`reference.npz`），根目录 `data.csv` 仍保留 20,000 条原始记录用于溯源，但**不附全部图片和全量特征**（README 写明）。
- 10 个案例是微调后模型在全量图库上搜出来的成功例子，`test.py --check` 末尾也会打印：`Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.`——**不能把它说成「准确率 100%」**，面试时主动说清这一点会显得严谨。
- 算法上两者完全一致：网页只是把候选特征换成 2 万条/10 万条，`similarity` 与 `rank` 一行都不用改。

### 2.7 一张图看清整个系统

<div class="figure">
<svg viewBox="0 0 980 620" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="项目四总体数据流">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/>
    </marker>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#1d4ed8"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#b45309"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#15803d"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="980" height="620" fill="#ffffff"/>

  <text x="490" y="30" text-anchor="middle" font-family="PingFang SC, Microsoft YaHei, sans-serif" font-size="19" font-weight="700" fill="#0f172a">NumPy 图文编码与检索：从网页输入到结果卡片</text>

  <!-- Text query lane -->
  <rect x="24" y="58" width="150" height="62" rx="10" fill="#eff6ff" stroke="#93c5fd"/>
  <text x="99" y="84" text-anchor="middle" font-size="14" font-weight="700" fill="#1e3a8a">① 文字查询</text>
  <text x="99" y="105" text-anchor="middle" font-size="12" fill="#334155">"a panda"</text>
  <line x1="174" y1="89" x2="214" y2="89" stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrowBlue)"/>

  <rect x="218" y="54" width="176" height="70" rx="10" fill="#ffffff" stroke="#93c5fd"/>
  <text x="306" y="78" text-anchor="middle" font-size="13" font-weight="700" fill="#1e3a8a">PreprocessText</text>
  <text x="306" y="96" text-anchor="middle" font-size="11.5" fill="#334155">BPE 分词（已提供）</text>
  <text x="306" y="113" text-anchor="middle" font-size="11.5" fill="#64748b">tokens [B,77]</text>
  <line x1="394" y1="89" x2="434" y2="89" stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrowBlue)"/>

  <rect x="438" y="46" width="232" height="86" rx="10" fill="#ffffff" stroke="#1d4ed8" stroke-width="1.6"/>
  <text x="554" y="70" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1e3a8a">TextEncoder（TODO-07）</text>
  <text x="554" y="89" text-anchor="middle" font-size="11.5" fill="#334155">12 层 · 因果注意力 · 宽 512 · 8 头</text>
  <text x="554" y="106" text-anchor="middle" font-size="11.5" fill="#334155">取 EOT 位置 → 投影 → 单位化</text>
  <text x="554" y="123" text-anchor="middle" font-size="11.5" fill="#64748b">text_vec [B,512]</text>
  <line x1="670" y1="89" x2="706" y2="89" stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrowBlue)"/>

  <!-- Image query lane -->
  <rect x="24" y="184" width="150" height="70" rx="10" fill="#fffbeb" stroke="#fbbf24"/>
  <text x="99" y="210" text-anchor="middle" font-size="14" font-weight="700" fill="#92400e">② 上传图片</text>
  <text x="99" y="231" text-anchor="middle" font-size="11.5" fill="#334155">dog.jpg</text>
  <line x1="174" y1="219" x2="214" y2="219" stroke="#b45309" stroke-width="2" marker-end="url(#arrowAmber)"/>

  <rect x="218" y="180" width="176" height="78" rx="10" fill="#ffffff" stroke="#fbbf24"/>
  <text x="306" y="203" text-anchor="middle" font-size="13" font-weight="700" fill="#92400e">PreprocessImage</text>
  <text x="306" y="221" text-anchor="middle" font-size="11.5" fill="#334155">短边 224 + 中心裁剪</text>
  <text x="306" y="238" text-anchor="middle" font-size="11.5" fill="#64748b">+ CLIP 均值方差（已提供）</text>
  <text x="306" y="253" text-anchor="middle" font-size="11" fill="#64748b">pixels [B,3,224,224]</text>
  <line x1="394" y1="219" x2="434" y2="219" stroke="#b45309" stroke-width="2" marker-end="url(#arrowAmber)"/>

  <rect x="438" y="168" width="232" height="100" rx="10" fill="#ffffff" stroke="#b45309" stroke-width="1.6"/>
  <text x="554" y="191" text-anchor="middle" font-size="13.5" font-weight="700" fill="#92400e">ImageEncoder（TODO-01~06）</text>
  <text x="554" y="209" text-anchor="middle" font-size="11.5" fill="#334155">patchify 49 块 → 768 维 → 加 CLS</text>
  <text x="554" y="226" text-anchor="middle" font-size="11.5" fill="#334155">12 层 · 双向注意力 · 宽 768 · 12 头</text>
  <text x="554" y="243" text-anchor="middle" font-size="11.5" fill="#334155">取 CLS → 投影 → 单位化</text>
  <text x="554" y="260" text-anchor="middle" font-size="11" fill="#64748b">img_vec [B,512]</text>
  <line x1="670" y1="219" x2="706" y2="219" stroke="#b45309" stroke-width="2" marker-end="url(#arrowAmber)"/>

  <!-- Gallery -->
  <rect x="712" y="78" width="244" height="196" rx="12" fill="#f8fafc" stroke="#94a3b8" stroke-dasharray="5 4"/>
  <text x="834" y="102" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">图库（预先编码好并存盘）</text>
  <text x="834" y="122" text-anchor="middle" font-size="11.5" fill="#475569">教师端：20,000 张图 / 100,000 条 caption</text>
  <text x="834" y="139" text-anchor="middle" font-size="11.5" fill="#475569">学生包：10 张精选演示图</text>
  <rect x="730" y="154" width="208" height="44" rx="8" fill="#e0f2fe" stroke="#7dd3fc"/>
  <text x="834" y="172" text-anchor="middle" font-size="11.5" font-weight="700" fill="#075985">image_features  [N, 512]</text>
  <text x="834" y="189" text-anchor="middle" font-size="10.5" fill="#0c4a6e">每行 = 一张图的 512 个浮点数</text>
  <rect x="730" y="208" width="208" height="44" rx="8" fill="#dcfce7" stroke="#86efac"/>
  <text x="834" y="226" text-anchor="middle" font-size="11.5" font-weight="700" fill="#166534">text_features  [M, 512]</text>
  <text x="834" y="243" text-anchor="middle" font-size="10.5" fill="#14532d">每行 = 一条 caption+headline 的 512 个数</text>

  <!-- scoring -->
  <rect x="180" y="330" width="620" height="104" rx="12" fill="#f0fdf4" stroke="#4ade80" stroke-width="1.8"/>
  <text x="490" y="356" text-anchor="middle" font-size="14.5" font-weight="700" fill="#166534">CLIP.similarity（TODO-08） + CLIP.rank（已提供）</text>
  <text x="490" y="380" text-anchor="middle" font-size="12.5" fill="#14532d">文字查图：[N,512] @ [512,1] → [N,1]；图片查文：[1,512] @ [512,M] → [1,M]</text>
  <text x="490" y="400" text-anchor="middle" font-size="12.5" fill="#14532d">单位化向量点积 = 余弦相似度；每行一个分数，按分数从大到小稳定排序</text>
  <text x="490" y="420" text-anchor="middle" font-size="11.5" fill="#166534">矩阵里的每个数，就是 PPT 里说的「query_feature @ row[feature]」逐项相乘再相加</text>
  <line x1="490" y1="290" x2="490" y2="326" stroke="#15803d" stroke-width="2" marker-end="url(#arrowGreen)"/>

  <!-- output -->
  <rect x="180" y="482" width="620" height="106" rx="12" fill="#ffffff" stroke="#94a3b8"/>
  <text x="490" y="507" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">结果：Top-K 与原始记录一起返回</text>
  <text x="490" y="531" text-anchor="middle" font-size="12.5" fill="#334155">文字搜图 → 返回图片路径 + 相似度 + caption/headline/URL</text>
  <text x="490" y="552" text-anchor="middle" font-size="12.5" fill="#334155">图片搜文 → 返回图库中已有 caption/headline + 相似度（检索，不是生成）</text>
  <text x="490" y="573" text-anchor="middle" font-size="11.5" fill="#64748b">test.py --check 还额外做：CLIP.contrastive_loss（TODO-09）验证训练目标函数</text>
  <line x1="490" y1="434" x2="490" y2="478" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- side note -->
  <rect x="820" y="330" width="140" height="258" rx="10" fill="#fefce8" stroke="#facc15"/>
  <text x="890" y="356" text-anchor="middle" font-size="12.5" font-weight="700" fill="#854d0e">读图顺序</text>
  <text x="890" y="380" text-anchor="middle" font-size="11.5" fill="#713f12">上排：文字搜图</text>
  <text x="890" y="400" text-anchor="middle" font-size="11.5" fill="#713f12">中排：图片搜文</text>
  <text x="890" y="424" text-anchor="middle" font-size="11.5" fill="#713f12">右边：存好的特征</text>
  <text x="890" y="448" text-anchor="middle" font-size="11.5" fill="#713f12">下边：统一打分排序</text>
  <text x="890" y="478" text-anchor="middle" font-size="11" fill="#a16207">两条路只差</text>
  <text x="890" y="495" text-anchor="middle" font-size="11" fill="#a16207">「编码器 + 比哪一列」</text>
  <text x="890" y="528" text-anchor="middle" font-size="11" fill="#a16207">其余完全相同</text>
</svg>
</div>

---

## 3. 零基础先修概念课（12 个比喻）

> 这一章是「给完全没学过机器学习的人讲清楚」。每个概念配三样东西：一句人话、一个生活比喻、它在项目里的位置。面试时如果老师问「你用自己的话讲讲 XX」，可以直接用这里的说法。

### 3.1 向量 / 特征 / 嵌入（Embedding）

- **人话**：把一张图或一句话，变成一串固定长度的数字（这里是 512 个 float32）。这串数字就是它在「语义空间」里的坐标，可以拿去算距离、算夹角。
- **比喻**：给每道菜打 512 项「口味评分卡」：甜度、咸度、辣度……相似的两道菜，评分卡每一项都接近。图像和文本各自打一张卡，但用的是同一套 512 个维度，所以能放在一起比。
- **在项目里**：`ImageEncoder.__call__` 返回 `[B,512]`，`TextEncoder.__call__` 返回 `[B,512]`。512 不是随便定的，是这两个塔最后一层投影的输出宽度，且必须是同一个 512 才能互相点积。

### 3.2 单位向量 / L2 归一化

- **人话**：把向量的长度缩放成 1，只保留方向。`v / ||v||`，其中 `||v|| = sqrt(v1² + v2² + … + v512²)`。
- **比喻**：每个人说话的音量不一样，归一化就是「统一音量」，只比较「说了什么方向的话」，不比较「声音多大」。
- **在项目里**：图像塔 TODO-06 Step 6–8，文本塔提供代码 Step 7–9。归一化后，点积 `a·b = |a||b|cosθ = cosθ`，所以点积就是余弦相似度，范围 [-1,1]。我们的实测范数在 0.9999999～1.0 之间。

### 3.3 点积与余弦相似度

- **人话**：两个向量对应位置相乘再相加。`a·b = a1b1 + a2b2 + … + a512b512`。因为都单位化了，它等于两向量夹角的余弦：方向越一致越接近 1，垂直为 0，相反为 -1。
- **比喻**：两个人对 512 个问题各自打 -1 到 +1 的分，把每道题的打分相乘再相加：意见一致时乘积大多为正，总分高；意见相反时总分低。
- **在项目里**：`CLIP.similarity` 的 `images @ texts.T`；PPT 里的 `query_feature @ row["img_feature"]`；网页卡片上的「余弦相似度」。
- **注意**：在 CLIP 这种训练过的空间里，随机图文对的相似度也不是 0，通常集中在 0.4～0.5（向量都挤在一个窄锥形区域里）；本项目 10 条配对对角是 0.743～0.812，非对角在 0.422～0.679。所以老师问「0.5 算高吗」，要答「看相对排序，不能脱离分布看绝对值」。

### 3.4 矩阵乘法（`@`）与批量计算

- **人话**：`[N,512] @ [512,M]` 得到 `[N,M]`，第 (i,j) 个元素是第 i 行与第 j 列的点积。一次算完 N×M 对。
- **比喻**：N 个学生、M 个标准答案，每人每份答案对照一遍，一次性得到一张 N×M 的成绩表。
- **在项目里**：`similarity(images, texts)` 就是 N 张图 × M 段文字的分数表；`x @ W.T + b` 是全连接层（线性变换）；注意力里的 `q @ k`、`probabilities @ v` 也是它。

### 3.5 线性层 / 权重为什么有时要转置

- **人话**：`y = x @ W.T + b`。权重 `W` 形状 `[out, in]`，`x` 是 `[..., in]`，转置后 `[in, out]` 才能相乘，结果 `[..., out]`。
- **比喻**：一张「out 行 × in 列」的换算表，每行是一把尺子，量一次输入得一个输出数。
- **在项目里（超级易错！）**：`qkv_weight`、`out_weight`、`fc1_weight`、`fc2_weight` 都是 PyTorch `nn.Linear` 的存储方式 `[out,in]`，所以代码里全部写 `weight.T`；而 `visual.proj`（`[768,512]`）和 `text_projection`（`[512,512]`）在权重文件里本来就是 `[in,out]`，代码里**直接乘、不转置**。文本里有三处注释专门提醒 `do NOT transpose`。面试官很可能就抓这一点。

### 3.6 LayerNorm（层归一化）

- **人话**：对每个 token 的 D 个特征，减均值、除以标准差，再乘可学习的 `weight` 加 `bias`：`(x-μ)/sqrt(σ²+1e-5) * w + b`。
- **比喻**：一次考试五门课难度不同，把每个人各科成绩换算成「标准分」，让数值回到同一把尺子上；`w` 和 `b` 再允许模型把尺子调粗调细。
- **在项目里**：`LayerNorm` 类（已提供）在 `image_encoder.py` 顶部；每个 `TransformerBlock` 里 `norm1`（注意力前）、`norm2`（MLP 前）各一次；图像塔还有 `ln_pre`（进 12 层前）和 `ln_post`（取 CLS 后）；文本塔有 `ln_final`（12 层后、取 EOT 前）。统计轴是最后一维（每个 token 自己归一化），不是跨 batch，所以叫 LayerNorm 而不是 BatchNorm。

### 3.7 注意力（Self-Attention）

- **人话**：每个 token 用三个向量参与：Query（我想找什么）、Key（我有什么标签）、Value（我的实际内容）。用 Q 和所有 K 做点积得到相关分数，softmax 变成权重，再对所有 V 加权求和。
- **比喻**：开讨论会。每个人（Query）拿着自己的问题去问全场：「谁跟我有关？」每个人的名牌（Key）跟他碰一下，越相关越亮；主持人把亮度换算成百分比（softmax），然后按百分比把每个人的发言内容（Value）汇总成这个人的新观点。
- **在项目里**：`MultiHeadAttention`（TODO-03）。对图像塔，50 个 token 两两可见；对文本塔，因果掩码只让第 i 个 token 看见 0..i。

### 3.8 缩放点积注意力为什么要除以 `sqrt(64)`

- **人话**：64 维向量点积的方差随维度增大；维数一大，分数绝对值容易很大，softmax 就会「一家独大」变成近似 one-hot，梯度几乎为 0。除以 `sqrt(64)=8` 把方差拉回 1。
- **比喻**：打分前把音量调回正常范围，避免一个人喊太大声，别人全听不见。
- **在项目里**：TODO-03 `scores = q @ k / math.sqrt(self.head_dim)`。注意除的是**每头维度 64**，不是总宽度 768，也不是序列长度。

### 3.9 Softmax 与「先减最大值」

- **人话**：把一排任意实数变成和为 1 的概率：`softmax(s)_i = exp(s_i) / Σ_j exp(s_j)`。计算时先令 `s' = s - max(s)`，数学结果完全一样，但避免 `exp(大数)` 溢出。
- **比喻**：把所有人的原始印象分换成「支持率百分比」；先给每人扣掉最高分，排名和相对差距不变，但不会出现天文数字。
- **在项目里**：TODO-03 Step 8–10（注意力权重）；TODO-09 Step 5–8（对比损失里的 softmax 与 -log）。

### 3.10 多头（Multi-Head）

- **人话**：把 D 维拆成 H 个头，每头 d=64 维，各自独立做一遍注意力，再把结果拼回 D 维，最后过一个输出线性层。
- **比喻**：12 个小组从不同角度读同一篇文章：有人看语法，有人看颜色，有人看位置；最后组长把 12 份笔记汇总成一份（`out_proj`）。
- **在项目里**：图像塔 D=768，H=12，d=64；文本塔 D=512，H=8，d=64。`split_heads`（TODO-02）拆，TODO-03 Step 12–13 拼。两个塔每头维度都恰好 64，所以 `math.sqrt(self.head_dim)` 都是 8。

### 3.11 残差、MLP 与 GELU

- **人话**：Transformer 的一层 = `x + Attention(LN(x))`，再 `+ MLP(LN(x))`。残差是「在原文上改」；MLP 是「每个 token 自己去加工」的两层全连接，中间维度放大 4 倍，激活函数用 GELU。
- **比喻**：老师收到一份作文（x），不是撕掉重写，而是先看一遍（LN）、提修改意见（Attention），把意见**附在原文后面**（残差）；再自己坐下把每个段落扩写成 4 倍的草稿（fc1）、筛掉没用的（GELU）、压回原长度（fc2），再附回原文。这样即使某一层没学到东西，信息也能直通下一层。
- **在项目里**：TODO-04。图像塔 `norm1/norm2`、`fc1: 768→3072`、`fc2: 3072→768`；文本塔 `512→2048→512`。GELU 用 `0.5*x*(1+erf(x/sqrt(2)))`（已提供）。

### 3.12 位置编码、CLS、EOT、因果掩码

这四个一起记：

- **位置编码**：Transformer 本身不知道顺序，给第 0～49 个（图像）或 0～76 个（文本）位置各学一个向量，加到 token 向量上。比喻：给每位排队的人发一个「座位号」，而不是把座位号写在脸上（不是拼接）。
- **CLS token**：图像塔在 49 个 patch 前面再放一个可学习的特殊 token（第 0 位），12 层之后只取它当整图代表。比喻：一场会议里坐在 0 号位的主持人，自己不负责某一小块图，但听所有人发言，最后由他做总结陈词。
- **EOT token**：文本末尾的 `<end_of_text>`（id 49407）。文本塔取序列中**第一个 EOT** 位置的输出作为整句代表。比喻：一个人把整句话听完后说「我说完了」，取他这句话时的理解作为整句话的总结。
- **因果掩码**：文本塔里第 i 个位置只能看见 0..i，看不见后面。比喻：考试时不能翻到下一页看答案。它顺便解决了 padding 问题：短句在 EOT 后面补 0（PAD），但 EOT 位置看不到它后面的 PAD，所以这个权重实现不需要额外的 padding-key mask——这一点代码注释特意说明了，面试很可能问。

<!-- PART2 -->
---

## 4. 逐行代码详解（9 组 TODO · 52 行新增代码）

### 4.0 新增代码总览

| TODO | 文件 / 方法 | 行号（完整版） | 步骤 | 新增行 | 一句话作用 |
|---|---|---|---:|---:|---|
| TODO-01 | `image_encoder.py` · `patchify` | L168、L171、L174 | 3 | 3 | 图片切成 49 个 32×32 patch，拉平成 `[B,49,3072]` |
| TODO-02 | `image_encoder.py` · `split_heads` | L41、L44 | 2 | 2 | 把 `[B,L,D]` 拆成 `[B,H,L,64]`，每个头独立算注意力 |
| TODO-03 | `image_encoder.py` · `attention` | L50、L53、L61、L64、L76、L79、L82、L85、L88、L91、L94 | 11 | 11 | Q/K/V 投影 → 缩放点积 → 因果掩码 → softmax → 加权求和 → 输出投影 |
| TODO-04 | `image_encoder.py` · `block` | L129、L132、L135、L138、L141、L144、L147、L150 | 8 | 8 | 把 LN、注意力、MLP、两条残差连成一个 Transformer 层 |
| TODO-05 | `image_encoder.py` · `embed` | L183、L189、L192 | 3 | 3 | patch 投影到 768 维，前拼 CLS，加位置向量 |
| TODO-06 | `image_encoder.py` · `image call` | L200、L203、L204、L207、L211、L214、L217、L220 | 7 | 8 | 12 层编码 → 取 CLS → 投影到 512 → 单位化 |
| TODO-07 | `text_encoder.py` · `text call` | L31、L32、L39–L44、L47、L51 | 4 | 10 | 12 层因果编码 → 找每个样本的第一个 EOT → 取向量 → 投影（随后已有单位化） |
| TODO-08 | `clip.py` · `similarity` | L40 | 1 | 1 | `[N,512] @ [512,M]` → `[N,M]` 余弦相似度矩阵 |
| TODO-09 | `clip.py` · `contrastive_loss` | L45、L51、L62、L66、L69、L72 | 6 | 6 | 对称对比损失：图→文、文→图两个方向交叉熵取平均 |
| **合计** |  |  | **45** | **52** |  |

> 说明：45 是「步骤空位」数；有两处步骤需要写 `for` 循环（TODO-06 Step 3 占 2 行、TODO-07 Step 2 与 Step 4 共占 8 行），所以物理代码行是 52 行。本手册不把任何提供的代码算作新增。

---

### 4.1 TODO-01 · `ImageEncoder.patchify`（`image_encoder.py` L165–174，新增 3 行）

> **一句话**：把 `[B,3,224,224]` 的图片切成 7×7=49 个 32×32 的小块，每块拉平成 `3×32×32=3072` 个数，最终得到 `[B,49,3072]`。

**形状流**

```
[B,3,224,224]  --reshape-->  [B,3,7,32,7,32]  --transpose-->  [B,7,7,3,32,32]  --reshape-->  [B,49,3072]
       │                          │                                  │                              │
   原始像素          高 224=7×32，宽 224=7×32          把"第几行第几列的小块"提到前面          49 个 patch，每个 3072 维
```

**新增代码（L168、L171、L174）**

```python
165    def patchify(self, images):
166        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072]."""
167        # Step 1: Separate patch-grid axes from pixels; [B,3,7,32,7,32]. [TODO-01]
168        grid = images.reshape(images.shape[0], 3, 7, 32, 7, 32)
169
170        # Step 2: Put patch rows/columns before patch pixels; [B,7,7,3,32,32]. [TODO-01]
171        grid = grid.transpose(0, 2, 4, 1, 3, 5)
172
173        # Step 3: Flatten in row-major patch order; 49 patches, 3*32*32=3072 pixels. [TODO-01]
174        return grid.reshape(images.shape[0], 49, 3072)
```

**L168** `grid = images.reshape(images.shape[0], 3, 7, 32, 7, 32)`

- **作用**：保持 B 不变，把通道 3 留下，把高 `224` 拆成 `(7 个 patch 行, 每行 32 像素)`，把宽 `224` 同样拆成 `(7 个 patch 列, 每列 32 像素)`。输出 `[B,3,7,32,7,32]`。reshape 不复制数据，只是换一种"看"同一段内存的方式。
- **教学**：一张 224×224 的海报，横着砍 6 刀、竖着砍 6 刀，就成了 7×7 张小卡片，每张 32×32。因为 `224 = 7×32`，所以可以在一个维度上直接一分为二——`reshape` 做的就是"把 224 这个抽屉分成 7 个大格、每格 32 层"。
- **为什么**：必须按 `(7,32)` 拆高、`(7,32)` 拆宽，才能让"同一小块里的 32×32 个像素"落在相邻的维度上。这是后面能把每个小块连续拉平成 3072 维的前提。
- **易错**：写成 `reshape(B, 3, 32, 7, 32, 7)` 也能跑（总元素数一样、shape 也合法），但那是把"32 行在前、7 行在后"——像素的空间顺序完全乱了，特征看起来还是 `[B,49,3072]`，数值全错。记住口诀：**先块号、后块内像素**：`7,32,7,32`。另外 `images.shape[0]` 不要写死成 10，否则 batch=1 时就挂了。

**L171** `grid = grid.transpose(0, 2, 4, 1, 3, 5)`

- **作用**：按轴号重新排列：原轴 `(0:B, 1:C, 2:块行, 3:块内高, 4:块列, 5:块内宽)` → 新轴 `(0:B, 2:块行, 4:块列, 1:C, 3:块内高, 5:块内宽)`，得到 `[B,7,7,3,32,32]`。只是换视图，不复制数据。
- **教学**：现在每个"格子"里同时混着 3 个颜色通道和 32×32 的像素。这一步像把混在一起的 49 个小信封分拣出来：先把"第几行第几列的块"放到前面，把"这个块自己的 3×32×32 个像素"打包放到后面。分拣完，`grid[b, r, c]` 就是第 b 张图、第 r 行第 c 列那个小块的完整内容。
- **为什么**：checkpoint 里的 `visual.conv1.weight` 是 `[768, 3, 32, 32]`，卷积核在 patch 内部按 **通道 C → 高 → 宽** 的 row-major 顺序排成 3072 个权重。只有当每个 patch 内部的数字也是"3 个通道，每个通道 32 行 32 列"时，拉平后逐位相乘才对应得上。transpose 就是让轴顺序和权重的存储顺序对齐。
- **易错**：漏掉这一步，直接 `images.reshape(B,49,3072)`：形状能对，但一个"patch"里混进了不同位置的像素，等于把海报撕碎后随机抓一把——模型输出会完全不对。也有人写成 `transpose(0,2,1,3,4,5)`（只换了行和通道），仍然错。

**L174** `return grid.reshape(images.shape[0], 49, 3072)`

- **作用**：把最后四个轴 `(7,7,3,32,32)` 按 row-major 拉平：7×7 个块按"从左到右、从上到下"排成 49 个，每个块内部 `3×32×32=3072` 个数按 C→H→W 排好。输出 `[B,49,3072]`，没有增加也没丢任何数。
- **教学**：把 49 个小信封按行号排成一条队，每个信封里 3072 个数字按固定顺序倒出来。第 0 个 patch 是左上角，第 6 个是右上角，第 7 个是第二行最左……第 48 个是右下角。
- **为什么**：`49 = 7×7`，`3072 = 3×32×32`；这个顺序必须和视觉 Transformer 的位置编码顺序（CLS 占第 0 位，patch 1～49 按行优先）一致，否则加了位置编码也对不上号。
- **易错**：把 49 写成 50（CLS 是后面 `embed` 才加的，这里只有 49 个 patch）；或者把 3072 写成 768（768 是投影后的特征宽度，不是原始像素数）。验证方法：`patchify(x)[0, 0]` 应当等于 `x[0, :, 0:32, 0:32].reshape(-1)`，`patchify(x)[0, 16]` 等于 `x[0, :, 64:96, 64:96].reshape(-1)`（第 2 行第 2 列，`2×7+2=16`）——我们在本机验证过都相等。

**30 秒讲法**

> patchify 做的是"切海报、装信封"。224=7×32，我先 reshape 成 `[B,3,7,32,7,32]` 把块行、块内像素分开；再 transpose 成 `[B,7,7,3,32,32]` 让每个小块自己带着 3×32×32 的像素；最后 reshape 成 `[B,49,3072]`。它等价于一个 kernel=32、stride=32 的卷积，只不过我们用 reshape+transpose 零拷贝地完成了。

**高频追问**

- **问：为什么不用 for 循环一块一块切？** 答：NumPy 的 reshape/transpose 是视图操作，不复制数据，速度快、代码短；而且整个流程能自动适配任意 batch。循环写法慢且容易写错边界。
- **问：transpose 之后数据在内存里还是连续的吗？** 答：不是。transpose 返回的是 non-contiguous 视图（只改了 strides）。后面的 `reshape` 在需要时会自动复制一份连续内存，结果是正确的，这点开销相对 12 层 Transformer 可以忽略。
- **问：怎么证明你的 patch 顺序没错？** 答：拿第 (0,0)、(2,2)、(6,6) 三个块和原图对应裁剪区域逐元素比较，全部 `array_equal`；最终图像特征与教师参考的最大误差 2.76e-07，如果顺序错了误差会是 0.1 量级，不可能通过 5e-4 的容差。

---

### 4.2 TODO-02 · `MultiHeadAttention.split_heads`（`image_encoder.py` L38–44，新增 2 行）

> **一句话**：把 `[B,L,D]` 的每个 token 的 D 个特征，拆成 H 个头的 `[B,H,L,64]`，让每个头独立地做注意力。

**形状流**

```
[B, L, D]  --reshape-->  [B, L, H, 64]  --transpose(0,2,1,3)-->  [B, H, L, 64]
  图像塔：D=768, H=12 → 每头 64
  文本塔：D=512, H=8  → 每头 64
```

**新增代码（L41、L44）**

```python
38    def split_heads(self, x):
39        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
40        # Step 1: Separate head and feature axes; [B,L,D] -> [B,L,H,64]. [TODO-02]
41        split = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)
42
43        # Step 2: Move the head axis before tokens; [B,L,H,64] -> [B,H,L,64]. [TODO-02]
44        return split.transpose(0, 2, 1, 3)
```

**L41** `split = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)`

- **作用**：把最后一维 D 拆成 `(H, 64)` 两层：`768 = 12×64`，`512 = 8×64`。输出 `[B,L,H,64]`：第 h 组 64 个特征就是第 h 个头的输入。这是纯视图，不复制数据。
- **教学**：每个 token 有 768 个数字，像一张有 12 列的登记表，每列 64 格。head 0 拿第 0～63 格，head 1 拿第 64～127 格……`reshape` 就是给这张表重新画竖线。
- **为什么**：`self.heads` 和 `self.head_dim` 都在 `__init__` 里算好（`head_dim = width // heads`），所以同一个 `split_heads` 能被图像（12 头）和文本（8 头）共用。`D` 必须写成 `H×head_dim` 的乘积形式，否则后面每头注意力维度对不上。
- **易错**：直接用 `reshape(B, H, L, 64)`——错！那会把"第几个 token"和"第几个头"的轴顺序搞反。原数组是 `[B,L,D]`，D 内部是"头 → 64 维"排列，所以必须先拆成 `[B,L,H,64]`，再 transpose。

**L44** `return split.transpose(0, 2, 1, 3)`

- **作用**：把轴从 `(B, L, H, 64)` 调成 `(B, H, L, 64)`：H 提到 L 前面。这样每个 `[L,64]` 切片就是一个头自己的完整序列。
- **教学**：刚才把 768 个数按"12 个小组各 64 个"分了组，现在把"12 个小组"整体挪到最外层——就像把 12 张不同的会议桌摆开，每张桌子上坐着 L 个 token，各开各的会。之后矩阵乘 `@` 会自动在 B 和 H 两个维度上分别执行，相当于 12 场会同时开。
- **为什么**：注意力要在每个头内部做 `[L,64] @ [64,L]`。只有把 H 放到 batch 旁边做前导轴，`q @ k` 才会对每个 (b,h) 独立地做 L×L 乘法，而不会把不同头混在一起。
- **易错**：`transpose(0,1,3,2)` 会把 L 和 64 对调（错）；而后面 TODO-03 Step 12 要把头拼回去，用的正是这个置换的逆操作 `transpose(0,2,1,3)`——**同一个轴交换做两次就还原**。

**30 秒讲法**

> 768 维里其实藏着 12 个 64 维的小组。先 reshape 成 `[B,L,12,64]` 把小组拆出来，再 transpose 成 `[B,12,L,64]` 把小组提到前面，变成 12 场并行的注意力；文本塔是 8 个头，同样是 64 维，所以共用同一个函数。

**高频追问**

- **问：为什么每头是 64 维？** 答：这是 ViT-B/32 和 CLIP 文本塔的结构设定：总宽度 768÷12=64，512÷8=64，两头恰好都是 64。若头数改了，`head_dim` 会跟着变，`sqrt(head_dim)` 也要自动跟着变（代码里写的正是 `self.head_dim` 而不是硬编码 64）。
- **问：多头和单头比，参数量变多了吗？** 答：没有。把所有头拼起来的总维度还是 D，QKV 投影矩阵还是 `[3D,D]`，注意力计算量也基本不变；多头只是把 D 维空间分成 H 个子空间并行建模不同关系。

---

### 4.3 TODO-03 · `MultiHeadAttention.__call__`（`image_encoder.py` L46–94，新增 11 行）

> **一句话**：完成一次完整的缩放点积多头自注意力：投影出 Q/K/V → 分头 → 算 `QKᵀ/√64` → （文本时）掩掉未来位置 → softmax → 乘 V → 拼头 → 输出投影。

**形状流（以图像层为例 B=1, L=50, D=768, H=12）**

```
x            [B,L,D]          [1,50,768]
qkv          [B,L,3D]         [1,50,2304]      ← 一次矩阵乘得到 Q|K|V 拼在一起
q,k,v        [B,L,D] ×3       [1,50,768] ×3
split_heads  [B,H,L,64] ×3    [1,12,50,64] ×3
k (转置后)   [B,H,64,L]       [1,12,64,50]
scores       [B,H,L,L]        [1,12,50,50]     ← 每个 query 对每个 key 的分数
probabilities[B,H,L,L]        [1,12,50,50]     ← 每行和为 1
context      [B,H,L,64]       [1,12,50,64]
拼头          [B,L,H,64]→[B,L,D] [1,50,768]
输出          [B,L,D]          [1,50,768]
```

**新增代码（加粗行为新增，其余为已提供）**

```python
46    def __call__(self, x, causal=False):
47        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
48        # Step 1: Apply the combined linear projection; [B,L,D] -> [B,L,3D]. [TODO-03]
49        # Original OpenCLIP linear weights are [out,in], so use weight.T.
50        qkv = x @ self.qkv_weight.T + self.qkv_bias
51
52        # Step 2: Slice the last axis into three D-feature arrays Q, K and V. [TODO-03]
53        q, k, v = np.split(qkv, 3, axis=-1)
54
55        # Step 3: Split each array into H heads; [B,L,D] -> [B,H,L,64]. (provided)
56        q = self.split_heads(q)
57        k = self.split_heads(k)
58        v = self.split_heads(v)
59
60        # Step 4: Transpose K's last two axes; [B,H,L,64] -> [B,H,64,L]. [TODO-03]
61        k = k.transpose(0, 1, 3, 2)
62
63        # Step 5: Multiply Q by K-transposed and divide by sqrt(64); [B,H,L,L]. [TODO-03]
64        scores = q @ k / math.sqrt(self.head_dim)
65
66        # Step 6: This OpenCLIP checkpoint has no text padding-key mask. (provided)
67        # Causal attention prevents future PAD tokens from affecting the EOT token.
68
69        # Step 7: For causal text attention, hide keys after each query position. (provided)
70        # A query at position i can only see keys 0 through i.
71        if causal:
72            for query in range(x.shape[1]):
73                scores[:, :, query, query + 1:] = -1e9
74
75        # Step 8: Subtract each row's maximum before exponentiating; [B,H,L,1]. [TODO-03]
76        row_max = scores.max(axis=-1, keepdims=True)
77
78        # Step 9: Exponentiate the shifted scores; [B,H,L,L]. [TODO-03]
79        weights = np.exp(scores - row_max)
80
81        # Step 10: Divide by each row's sum to obtain attention probabilities. [TODO-03]
82        probabilities = weights / weights.sum(axis=-1, keepdims=True)
83
84        # Step 11: Weight the values by these probabilities; [B,H,L,64]. [TODO-03]
85        context = probabilities @ v
86
87        # Step 12: Move tokens before heads; [B,H,L,64] -> [B,L,H,64]. [TODO-03]
88        context = context.transpose(0, 2, 1, 3)
89
90        # Step 13: Join H heads back into D features; [B,L,H,64] -> [B,L,D]. [TODO-03]
91        context = context.reshape(x.shape[0], x.shape[1], self.width)
92
93        # Step 14: Apply the output linear projection; [B,L,D]. [TODO-03]
94        return context @ self.out_weight.T + self.out_bias
```

**L50** `qkv = x @ self.qkv_weight.T + self.qkv_bias`

- **作用**：一次线性变换把每个 token 的 D 维输入变成 3D 维，`[B,L,D] @ [D,3D] → [B,L,3D]`（图像 768→2304，文本 512→1536）。`qkv_bias` 形状 `[3D]`，通过广播加到每个 batch、每个 token 上。输出最后 D 列是 Q，中间 D 列是 K，最后 D 列是 V（vLLM/PyTorch 的 `in_proj` 都是这个顺序）。
- **教学**：同一个 token 要分别扮演三个角色：提问者 Q、被查询的标签 K、实际内容 V。与其做三次矩阵乘，不如把三套权重上下拼成一个大矩阵，算一次就同时得到三份"角色卡"——像一份表格三栏一起填。
- **为什么**：`qkv_weight` 存的是 `[3D,D]`（PyTorch `Linear(in=D, out=3D)` 的格式），所以要紧跟 `.T` 变成 `[D,3D]` 才能和 `x` 的最后一维相乘。用一次矩阵乘而不是三次，是为了和权重文件里 `in_proj_weight` 的布局一致，也更省事。
- **易错**：忘写 `.T` 会直接报 shape 错（`[B,L,768] @ [2304,768]` 不合法），属于"幸运的错误"；但同样的错误如果发生在方阵上（例如 `out_proj` `[768,768]` 忘了转置）就不会报错，只会结果错——所以不要靠报错来检查，所有 `[out,in]` 权重一律写 `.T`。

**L53** `q, k, v = np.split(qkv, 3, axis=-1)`

- **作用**：沿最后一维把 `[B,L,3D]` 平均切成 3 份，每份 `[B,L,D]`，分别赋给 q、k、v。`np.split(数组, 3, axis=-1)` 返回三个视图组成的列表，直接解包。
- **教学**：一张 2304 列的长表折成三折，每折 768 列：第一折"我要找什么"，第二折"我是什么标签"，第三折"我能提供什么内容"。
- **为什么**：权重 `in_proj_weight` 的行按 `[Q 的 768 行 | K 的 768 行 | V 的 768 行]` 排列，所以输出列顺序就是 Q、K、V；`axis=-1` 确保对最后一维切，而不是对 batch 或 token 切。
- **易错**：写成 `axis=0` 或 `axis=1` 会把 batch/ token 切坏；等价的写法是 `q, k, v = qkv[..., :D], qkv[..., D:2*D], qkv[..., 2*D:]`。

**L61** `k = k.transpose(0, 1, 3, 2)`

- **作用**：把每个头的 K 从 `[B,H,L,64]` 变成 `[B,H,64,L]`，即对最后两个轴转置，得到每个头的 Kᵀ。batch 轴和 head 轴不动。
- **教学**：Q 是 L 个 64 维的问题，K 是 L 个 64 维的标签。要做"每个问题和每个标签的内积"，就要把标签表横过来放，才能用一次矩阵乘得到 L×L 的对照表。
- **为什么**：`q @ k` 要求 q 的最后一维 (64) 与 k 的倒数第二维相等，所以 k 必须是 `[B,H,64,L]`；同时 B、H 两个前导维相同，`@` 会逐对相乘，得到 `[B,H,L,L]`。
- **易错**：写成 `k.T` 会把**所有**轴反过来变成 `[64,L,H,B]`，shape 完全乱套。只交换最后两个轴用 `transpose(0,1,3,2)` 或 `swapaxes(-1,-2)`。

**L64** `scores = q @ k / math.sqrt(self.head_dim)`

- **作用**：`[B,H,L,64] @ [B,H,64,L] → [B,H,L,L]`。scores[b,h,i,j] = 第 i 个 query 与第 j 个 key 的点积，再除以 `sqrt(64)=8`。每个头各自得到一张 L×L 的"相关度表"。
- **教学**：50 个人每人拿一个问题去问 50 个人的名牌，每人得到 50 个"契合度"分数；除以 8 是"把分数缩回正常音量"，免得后面的 softmax 被几个特别大的数垄断。
- **为什么**：点积的方差随维度线性增长（64 维点积的标准差约 8 倍），不缩放会让 softmax 输出接近 one-hot、梯度几乎消失。缩放因子是 `1/√d_k`（d_k=每头维度=64），这是 Transformer 原论文的公式。
- **易错**：除成 `sqrt(768)`（总宽度）或 `sqrt(50)`（序列长度）都不对；还有人写成 `scores = (q @ k) ** 0.5`，那是开方不是缩放。注意这里先缩放再过 causal mask 和 softmax，位置不能乱（在 softmax 之后除就破坏了每行和为 1）。

**L76** `row_max = scores.max(axis=-1, keepdims=True)`

- **作用**：对每个 `(b,h,query)` 这一行，在全部 key（最后一维）里取最大值，形状 `[B,H,L,1]`。`keepdims=True` 保留被归约的维度为 1，方便下一步广播。
- **教学**：给每一行先找"最高分"，后面 everyone 都减去它——最高的变 0，其余变负数，这样 `exp` 之后最大是 1，不会溢出。
- **为什么**：softmax 对"同时减去一个常数"不变：`exp(s_i - m)/Σexp(s_j - m) = exp(s_i)/Σexp(s_j)`；而如果不减，`scores` 可能是几十甚至上百，`exp` 在 float32 里会溢出成 `inf`，`inf/inf = nan`。
- **易错**：**漏掉 `keepdims=True`** 是本节最隐蔽的 bug：`scores.max(axis=-1)` 形状 `[B,H,L]`，与 `[B,H,L,L]` 相减时会按最后一维对齐，变成"每一列减去该列的最大值"，完全不是按行，结果仍然能跑、不报错，但 softmax 维度错了。记住 `keepdims` 不能省。

**L79** `weights = np.exp(scores - row_max)`

- **作用**：逐元素取指数，得到非负的未归一化权重，形状 `[B,H,L,L]`。每行最大值那一项变成 `e^0 = 1`，其余在 (0,1] 之间；被因果掩码写成 `-1e9` 的位置，减去有限的最大值后仍约 `-1e9`，`exp` 下溢为 0。
- **教学**：把分数变成"热度"：最高分热度 1，差一点就低一点，差很多就接近 0；被遮住的未来位置热度直接是 0，相当于没看见。
- **为什么**：这就是 softmax 的分子部分。先 exp 才能把所有分数变成正数并放大差距；`-1e9` 而不是 `-inf` 是工程习惯——避免整行都是 `-inf` 时 `inf-inf` 产生 nan（虽然每行至少有自身这个合法 key，但留有余量总是好的）。
- **易错**：写成 `np.exp(scores) - row_max`（把减 max 放到 exp 外面）不是 softmax，数值也不稳定。

**L82** `probabilities = weights / weights.sum(axis=-1, keepdims=True)`

- **作用**：每个 query 行除以该行所有 key 的权重之和，使每行和为 1，得到真正的注意力概率，形状 `[B,H,L,L]`。`keepdims=True` 让分母形状 `[B,H,L,1]` 能对齐广播。
- **教学**：把"热度"换成"注意力百分比"：比如 50 个 key 的热度加起来是 7.3，每个除以 7.3，变成百分比，加起来正好 100%。softmax 的第二半就在这里。
- **为什么**：注意力输出是 value 的加权平均，权重必须非负且和为 1，才叫"平均"；否则输出尺度会随序列长度乱飘。
- **易错**：`axis=-1` 是对 key 方向求和（每个 query 分配 100% 注意力给所有 key），绝不能写成 `axis=-2`（那是对 query 方向求和，变成每个 key 被分配 100%——完全反了）。同样不能漏 `keepdims`。

**L85** `context = probabilities @ v`

- **作用**：`[B,H,L,L] @ [B,H,L,64] → [B,H,L,64]`。对每个 query，按概率对所有 value 加权求和，得到这个 query 经过"开会"后的新表示。
- **教学**：每个人按"注意力百分比"去听别人的发言：60% 听 A，30% 听 B，10% 听 C，最后整理成自己的一段新笔记，笔记长度还是 64。
- **为什么**：这就是"加权平均"。注意这里 `v` 还是 `[B,H,L,64]`（不需要转置），概率矩阵在左、value 在右：每行概率与每个 64 维 value 线性组合。
- **易错**：写成 `v @ probabilities`（形状不对）或 `probabilities.T @ v`（那变成 key 方向的汇总而不是 query 方向）。

**L88** `context = context.transpose(0, 2, 1, 3)`

- **作用**：`[B,H,L,64] → [B,L,H,64]`，把 L 换回第 1 维、H 放到第 2 维，是 TODO-02 `transpose(0,2,1,3)` 的逆操作。
- **教学**：12 个小组开完会，各自把 64 人的笔记按原座位号排回 L 个位置，再把 12 个小组的笔记并排放在每个座位旁边，准备装订成一份。
- **为什么**：下一步要把同一 token 的 H 组特征拼回 D 维，必须让 H 紧挨在 64 前面、L 在前面，这样 reshape 才能把 `(H,64)` 合成一个 D。
- **易错**：忘了这一步直接 reshape，拼出来的 768 维里会混合不同 token 的不同头——静默错误，shape 对但全乱。

**L91** `context = context.reshape(x.shape[0], x.shape[1], self.width)`

- **作用**：把 `[B,L,H,64]` 的后两维合并成 `H×64 = D`，得到 `[B,L,D]`。`self.width` 是 `__init__` 里从 `out_bias.shape[0]` 读出的 D（图像 768、文本 512）。
- **教学**：把 12 组笔记按组号顺序装订成一份 768 页的合订本——和当初拆成 12 组时的顺序一一对应，所以能还原。
- **为什么**：多头最终要还原成模型原来的宽度 D，才能做残差相加和下一层输入。
- **易错**：把最后两维写成 `reshape(B,L,64,self.heads)` 顺序反了（那会重新排列组号）；或者把 `self.width` 写成 768 硬编码，文本塔（512）就挂了。

**L94** `return context @ self.out_weight.T + self.out_bias`

- **作用**：对拼回来的 `[B,L,D]` 再做一次线性变换 `[B,L,D] @ [D,D] + [D] → [B,L,D]`，混合各个头的输出，作为整层的注意力输出。
- **教学**：12 个小组长的笔记各自有各组的行文习惯，最后由总编（out_proj）统一润色成一份通顺的稿件；这一层还负责把"不同头的结论"融合起来。
- **为什么**：`out_proj.weight` 同样是 `[out,in]=[D,D]` 的 PyTorch 布局，必须 `.T`。虽然 D×D 的方阵不转置也能算，但含义完全不对——这是最危险的"不报错错误"。
- **易错**：漏 `.T`；或把 `out_bias` 广播错（它 `[D]` 对最后一维，正好正确）。

**30 秒讲法**

> 一次多头注意力：先用一个大矩阵乘同时算出 Q、K、V，切三份、分头；K 最后两轴转置后与 Q 相乘、除以 √64 得到 L×L 分数；文本塔再把未来位置设成 -1e9（因果掩码）；每行减最大值防溢出、exp、归一化得到注意力百分比；百分比乘 V 汇总每个 query 的新表示；最后拼回头、过 out_proj。全程形状 `[B,L,D] → [B,H,L,64] → [B,H,L,L] → [B,H,L,64] → [B,L,D]`。

**高频追问**

- **问：Q、K、V 各自代表什么？为什么不能只用 x@x？** 答：Q 是"我想找什么"，K 是"我是什么"，V 是"我能给什么"。分开投影让模型可以学习"拿什么去匹配别人、亮出什么给别人认领、到最后贡献什么"，表达能力和稳定性都远好于用同一份向量既当查询又当键。这是 Transformer 论文的核心设计（QK 不共享 V 的投影）。
- **问：因果掩码为什么只对文本开？图像为什么不用？** 答：一张图的 49 个 patch 之间没有"先来后到"，左上角可以看右下角，所以双向可见（`causal=False`）；而文本是序列，为了保证位置 i 只能依赖 ≤i 的内容（与训练方式一致、并防止 EOT 看到其后的 PAD），用下三角掩码 `causal=True`。代码里同一套 `MultiHeadAttention` 用 `causal` 开关复用。
- **问：掩码是在加 softmax 之前还是之后？为什么是 `-1e9` 而不是 `-inf`？** 答：在缩放之后、减最大值之前。要改的是"分数"，这样 exp 后未来位置是 0。用 `-1e9` 是留安全余量，避免整行 `-inf` 时出现 `nan`；因为每行至少包含当前位置本身，所以最大值总是有限的。
- **问：如果不减 `row_max`，什么时候会炸？** 答：分数大时 exp 溢出 float32（>3.4e38），得到 `inf`，再归一化变成 `nan`。小模型、短序列可能碰巧不炸，所以这个 bug 很隐蔽；要能主动说出来"先减最大值是数值稳定，不是数学必须"。
- **问：为什么注意力是 O(L²)？L 多大会有负担？** 答：scores 形状 `[B,H,L,L]`，做一次 `[L,64]@[64,L]` 是 O(L²·64)，概率乘 V 也是 O(L²·64)。本图 L=50（2500 个分数/头/层），文本 L=77；远没到长文本的瓶颈，但在需要长上下文的模型里这就是主要开销之一。

---

### 4.4 TODO-04 · `TransformerBlock.__call__`（`image_encoder.py` L126–150，新增 8 行）

> **一句话**：把一层 Transformer 的零件连起来：LN → 注意力 → 残差；LN → 第一层全连接扩 4 倍 → GELU → 第二层全连接压回 → 残差。

**形状流**

```
x        [B,L,D]          （图像 D=768，文本 D=512）
norm1(x) [B,L,D] → attention → attended [B,L,D] → x = x + attended  (残差 1)
norm2(x) [B,L,D] → fc1 [B,L,4D] → GELU [B,L,4D] → fc2 [B,L,D] → x + projected (残差 2)
```

**新增代码（L129、L132、L135、L138、L141、L144、L147、L150）**

```python
126    def __call__(self, x, causal=False):
127        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
128        # Step 1: Normalize features before attention; [B,L,D]. [TODO-04]
129        normalized = self.norm1(x)
130
131        # Step 2: Run attention with the supplied causal settings. [TODO-04]
132        attended = self.attention(normalized, causal)
133
134        # Step 3: Add the attention output to the original input (first residual). [TODO-04]
135        x = x + attended
136
137        # Step 4: Normalize again before the MLP; [B,L,D]. [TODO-04]
138        normalized = self.norm2(x)
139
140        # Step 5: Apply the first linear layer; [B,L,D] -> [B,L,4D]. [TODO-04]
141        hidden = normalized @ self.fc1_weight.T + self.fc1_bias
142
143        # Step 6: Apply GELU to the 4D hidden features. [TODO-04]
144        hidden = self.gelu(hidden)
145
146        # Step 7: Apply the second linear layer; [B,L,4D] -> [B,L,D]. [TODO-04]
147        projected = hidden @ self.fc2_weight.T + self.fc2_bias
148
149        # Step 8: Add the MLP output to x (second residual); [B,L,D]. [TODO-04]
150        return x + projected
```

**L129** `normalized = self.norm1(x)`

- **作用**：注意力之前先做一次层归一化（pre-norm），形状不变 `[B,L,D]`。
- **教学**：开会前先把每个人手里的材料整理成统一格式、去掉"噪音大小"的差异（归一化），大家才能平等地比较谁和谁相关。
- **为什么**：Transformer 的 pre-norm 结构：注意力和 MLP 都作用在"归一化后的 x"上，残差却加回"原始的 x"。这样主干通路（residual stream）一直保持原始尺度，深层堆叠更稳、更容易训练。
- **易错**：把归一化结果直接覆盖 x（`x = self.norm1(x)`）再加残差，就变成了另一套结构且错了。注意残差加的是**原 x**。

**L132** `attended = self.attention(normalized, causal)`

- **作用**：调用 `MultiHeadAttention`，把 `causal` 原样传进去（图像层 `False`、文本层 `True`），得到 `[B,L,D]` 的上下文表示。
- **教学**：把整理好的材料送进 12 人（头）讨论会，每个人带回一份"听完大家发言后的新笔记"。
- **为什么**：`causal` 必须一路透传，否则文本塔会偷偷变成双向注意力。`TransformerBlock` 是图像、文本共享的同一个类，靠这个参数区分。
- **易错**：写成 `self.attention(normalized)` 漏掉 `causal`，参数默认 `False`，文本塔就失去因果性——形状全对、数值会错，且非常难发现。

**L135** `x = x + attended`

- **作用**：第一条残差连接：把注意力输出加回原始的 x（不是归一化后的），得到更新后的 `[B,L,D]`。
- **教学**：不是把草稿扔掉换新的，而是在原稿末尾"附上一份修改意见"；即使这份意见写得很一般，原稿也完整保留，下一层还能继续用。
- **为什么**：残差让梯度可以沿恒等路径直接反传，缓解深层网络梯度消失；同时让每层只学"增量修正"，12 层堆起来才训得动。这是 ResNet 的经典思想。
- **易错**：写成 `x = normalized + attended`（把归一化值混进去）或者 `attended = attended + x` 后返回错对象；注意这里重新绑定了局部变量 `x`，下面 LN2 用的是更新后的 x。

**L138** `normalized = self.norm2(x)`

- **作用**：第二次层归一化，作用于"经过注意力更新后的 x"，形状 `[B,L,D]`，准备送进 MLP。
- **教学**：讨论会结束，大家各自的笔记长度、波动又不一样了，进"独立自习"（MLP）前再统一整理一次格式。
- **为什么**：每个子层（注意力、MLP）之前各有一个 LN，这是 pre-norm Transformer 的标准配置；`norm1`/`norm2` 各自有独立的可学习 weight/bias。
- **易错**：复用 `norm1` 的缓存/输出，或者把 LN2 加在残差之后（那样结构就不是这个 checkpoint 训练时的结构）。

**L141** `hidden = normalized @ self.fc1_weight.T + self.fc1_bias`

- **作用**：第一层全连接：`[B,L,D] @ [D,4D] + [4D] → [B,L,4D]`。图像 `768→3072`，文本 `512→2048`，每个 token 独立加工（token 之间不交流）。
- **教学**：讨论会之后每个人回到自己座位"独立头脑风暴"：把 768 个要点先摊开成 3072 个更细的想法。这一步是逐 token 的，前后座之间不会互相偷看。
- **为什么**：`fc1_weight` 形状 `[4D,D]`（PyTorch Linear 格式），所以要 `.T`；`fc1_bias` `[4D]` 广播到 `[B,L,4D]`。扩张到 4 倍是 Transformer 的惯例，给非线性激活留出足够的表达空间。
- **易错**：`.T` 漏掉会报错（`[B,L,D]@[4D,D]` 维度不匹配），这点比方阵安全；`axis` 不用操心，因为 `@` 自动作用在最后两维。

**L144** `hidden = self.gelu(hidden)`

- **作用**：逐元素应用 GELU 非线性激活，形状不变 `[B,L,4D]`。`GELU(x) = 0.5*x*(1+erf(x/√2))`，已由 `GELU` 类用标准库 `math.erf` 实现，结果保持 float32。
- **教学**：把 3072 个想法逐个"过筛子"：特别负面的直接归零（别说了），正面的照常通过，接近 0 的按概率轻轻放行——比 ReLU 的"一刀切"更柔和。
- **为什么**：两层线性层之间必须有非线性，否则 `W2(W1x) = (W2W1)x` 会退化成一层。GELU 是 CLIP/Transformer 常用的平滑激活，checkpoint 是按它训练的，换成 ReLU 数值就对不上。
- **易错**：忘了激活 → 两层全连接退化、数值偏差大但 shape 正常，是最难发现的错误之一；或者自己用 `np.maximum(x,0)` 近似成 ReLU，参考误差会超出容差。

**L147** `projected = hidden @ self.fc2_weight.T + self.fc2_bias`

- **作用**：第二层全连接：`[B,L,4D] @ [4D,D] + [D] → [B,L,D]`，把 4 倍宽的表示压回模型宽度。`fc2_weight` 形状 `[D,4D]`，`.T` 后 `[4D,D]`。
- **教学**：把 3072 个细碎想法浓缩回 768 个要点，准备交回给下一层讨论会。
- **为什么**：与 fc1 对称，把宽度还原成 D 才能做残差相加，也才能堆叠成任意多层（每层输入输出形状相同）。这一点是 Transformer 能叠 12 层的前提。
- **易错**：忘记 `.T`（会报错，安全）；把 4D 和 D 写反（同样会报错）。

**L150** `return x + projected`

- **作用**：第二条残差连接：把 MLP 的结果加回注意力更新后的 x，输出 `[B,L,D]`，交给下一层 TransformerBlock。
- **教学**：自习成果不是另起一份档案，而是"补充到刚才的会议纪要里"；原纪要保留，新想法叠加，传给下一轮会议。
- **为什么**：残差 2 与残差 1 一样，保证梯度直通、每层只学修正量。返回的 shape 与输入完全一致，所以 12 层能像流水线一样首尾相接。
- **易错**：返回 `projected` 而不是 `x + projected`（丢掉了主干信息）；或者写成 `normalized + projected`（应该加在未归一化的 x 上）。

**30 秒讲法**

> 一层 Transformer 就是两个"归一化—子层—残差"模块串联。第一部分：x 先 LN，过带 causal 开关的多头注意力，结果加回原 x；第二部分：更新后的 x 再 LN，过 768→3072 的 fc1、GELU、3072→768 的 fc2，结果再加回 x。所有全连接权重都是 [out,in]，都要转置；两条残差保证深层可训练；输入输出形状不变，所以能堆 12 层。

**高频追问**

- **问：pre-norm 和 post-norm 的区别？这里为什么用 pre-norm？** 答：pre-norm 是 `x + F(LN(x))`，归一化放在子层输入前；post-norm 是 `LN(x + F(x))`，放在残差相加之后。pre-norm 的主干通路（x 直通）没有被 LN 改动，梯度传播更直接，深层更稳定，现代 ViT/CLIP 基本都是 pre-norm。这个 checkpoint 的参数名 `ln_1`/`ln_2` 也对应 pre-norm 结构；如果写成 post-norm，数值直接对不上参考。
- **问：MLP 为什么要先扩 4 倍再压回来？** 答：类比"先把问题拆细再归纳"：更宽的隐藏层给 GELU 提供更多可分维的非线性组合空间，再线性压回 D 与残差对齐。这是 Transformer 原论文沿用的 4D 设计，该 checkpoint 也是按 4D 训练的，不能改。
- **问：如果我去掉残差会怎样？** 答：12 层直接串联，梯度需要逐层反传，容易消失/爆炸，训练困难；而且每层必须"重写"整个表示，而不是学增量。引用 ResNet 的思想即可。
- **问：LayerNorm 里的 1e-5 干嘛的？** 答：防止这 768 个特征几乎相同时方差为 0，除零产生 inf/nan。

---

### 4.5 TODO-05 · `ImageEncoder.embed`（`image_encoder.py` L176–192，新增 3 行）

> **一句话**：把 49 个 patch 从 `[B,49,3072]` 投影到 `[B,49,768]`，前面拼上一个可学习的 CLS 得到 50 个 token，再加上 50 个位置向量。

**形状流**

```
patches   [B,49,3072]  --@ patch_weight.T [3072,768]-->  [B,49,768]
cls       [1,1,768]    --np.tile(B)-->                    [B,1,768]
concatenate([cls, patches], axis=1)                       [B,50,768]
+ self.position [50,768]  (广播)                          [B,50,768]
```

**新增代码（L183、L189、L192）**

```python
176    def embed(self, images):
177        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
178        # Step 1: Turn the pixels into forty-nine patch vectors; [B,49,3072]. (provided)
179        patches = self.patchify(images)
180
181        # Step 2: Project each patch to 768 features; [B,49,768]. [TODO-05]
182        # The original patch convolution has no bias and uses [out,in] weights.
183        patches = patches @ self.patch_weight.T
184
185        # Step 3: Repeat the CLS token for every image; [1,1,768] -> [B,1,768]. (provided)
186        cls = np.tile(self.cls, (images.shape[0], 1, 1))
187
188        # Step 4: Prepend CLS to the patch sequence; [B,50,768]. [TODO-05]
189        tokens = np.concatenate([cls, patches], axis=1)
190
191        # Step 5: Add the learned position vectors by broadcasting; [B,50,768]. [TODO-05]
192        return tokens + self.position
```

**L183** `patches = patches @ self.patch_weight.T`

- **作用**：`[B,49,3072] @ [3072,768] → [B,49,768]`。每个 32×32×3 的 patch 被线性投影成一个 768 维向量，49 个 patch 共用同一个投影矩阵（就像卷积核在所有位置共享参数）。`self.patch_weight` 在 `__init__` 里已由 `visual.conv1.weight` 从 `[768,3,32,32]` reshape 成 `[768,3072]`，即 `[out,in]`，所以这里要 `.T`；这个 checkpoint 的 conv1 没有 bias（我们在 `openclip.npz` 里确认不存在 `visual.conv1.bias` 键）。
- **教学**：49 张 3072 个像素的小图，经过同一台"翻译机"翻译成 49 个 768 维的语义特征。等价于用 768 个 32×32 的滤镜去扫描原图，每个滤镜在每个位置给一个分数——只不过我们用矩阵乘一次性算完。
- **为什么**：ViT 把 patch 当"词"，需要把像素空间线性映射到模型宽度 768；这与nn.Conv2d(kernel=32, stride=32) 的数学结果完全一样（每个输出位置对应一个不重叠 patch 与卷积核的点积）。没有 bias 是权重文件本身的设定，不要自己加。
- **易错**：把 `.T` 写两次或不写都会报错（除非 shape 碰巧匹配）；`patch_weight` 在 `__init__` 已经是 `[768,3072]`，不要再对权重做别的 reshape；忘记加 bias 是对的（没有 bias），但别自己加 `np.zeros` 以外的操作。

**L189** `tokens = np.concatenate([cls, patches], axis=1)`

- **作用**：把 `[B,1,768]` 的 CLS 放到 `[B,49,768]` 的 patch 序列前面，沿 token 轴拼接，得到 `[B,50,768]`。CLS 位于第 0 号位置，patch 依次是 1～49 号。
- **教学**：50 人开会，0 号座位坐一个"主持人不属于任何一块图"的 CLS，49 个 patch 各占一个座位，按左上到右下排好。之后每个人都能和所有人交流，主持人也听得到全部 49 块。
- **为什么**：ViT 需要且只需要一个固定位置的 token 用来汇总全图（后面 TODO-06 只取第 0 位）；用 `concatenate` 沿 `axis=1`（token 维），不是 `stack`（会新增一维），也不是 `axis=0`（batch 维）/ `axis=2`（特征维）。
- **易错**：写成 `[patches, cls]` 会把 CLS 放到末尾，后面 `x[:,0]` 取到的就是第一个 patch 而不是 CLS；`axis` 写错会导致形状或语义错。

**L192** `return tokens + self.position`

- **作用**：把 `[50,768]` 的 50 个可学习位置向量加到 `[B,50,768]` 上，NumPy 自动广播到每个 batch，得到带位置信息的 token 序列 `[B,50,768]`。
- **教学**：给 50 个座位各贴一个"座位号牌"（50 个不同的 768 维向量），把座位号信息"加进"每个人的资料里——不是另贴一张纸（拼接），而是直接融进已有内容（加法）。因为每个座位加的数不同，模型就能分辨"谁在左上角、谁在右下角"。
- **为什么**：Transformer 的注意力对 token 顺序是置换不变的（把 49 个 patch 打乱，点积结果只是跟着换位置），需要注入位置信息。ViT 用可学习的绝对位置向量（`visual.positional_embedding` 形状 `[50,768]`），CLS 对应第 0 行，patch 1～49 对应后 49 行；加法广播省内存且和权重训练方式一致。
- **易错**：写成 `np.concatenate([tokens, self.position], ...)` 会变成 `[B,50,1536]`（错）；广播时 `self.position` 形状是 `[50,768]`，别去 `transpose` 它；顺序上要先拼 CLS 再加位置（位置 0 是给 CLS 的），如果先加位置再拼 CLS 就错位一位。

**30 秒讲法**

> embed 分三步：patchify 得到 49 个 3072 维像素块；乘 `patch_weight.T` 投影到 768 维（等价于 32×32、步长 32 的卷积，无 bias）；用 tile 把可学习 CLS 复制 B 份拼到最前面，得到 50 个 token；最后加 50×768 的位置编码（广播到 batch）。输出 `[B,50,768]`，其中第 0 个是 CLS。

**高频追问**

- **问：CLS 是可学习的吗？它为什么能代表整张图？** 答：是，`visual.class_embedding` 是一个形状 `[768]` 的可学习参数，被 reshape 成 `[1,1,768]` 后复制到每个样本。它本身不来自任何 patch，但经过 12 层注意力，作为第 0 号 token 可以与所有 patch 交互，把全图信息汇总到自己身上；训练时它一直是"最终要用的那个输出位置"，所以梯度会把它训练成全图摘要。
- **问：为什么位置编码是加而不是拼？** 答：拼接会让维度变成 1536、后面所有线性层结构都要改，参数量和权重文件都对不上；加法保持 768 维不变，且训练好的位置向量是"叠加在内容上"的一组偏置，计算更省。
- **问：为什么给图像也加位置？不是不需要顺序吗？** 答：图像块虽然没有语法顺序，但它们的空间位置（哪块在左上、哪块在右下）对理解图像非常重要（例如人脸的部件位置）；ViT 给每个 patch 固定的行列位置编码，让模型知道"这块是天空的左上角还是地面右下角"。而且这种行优先顺序必须和 patchify 的拉平顺序一致。

<!-- PART3 -->
---

### 4.6 TODO-06 · `ImageEncoder.__call__`（`image_encoder.py` L194–220，新增 8 行）

> **一句话**：把嵌入好的 50 个视觉 token 送进 12 层 Transformer（双向可见），取第 0 个 CLS，经 post_norm 和 visual.proj 投到 512 维共享空间，最后单位化。

**形状流**

```
[B,3,224,224]
  └─ embed() → x [B,50,768]
        └─ pre_norm (ln_pre) → [B,50,768]
              └─ 12 × TransformerBlock(causal=False) → [B,50,768]
                    └─ x[:, 0] 取 CLS → [B,768]
                          └─ post_norm → [B,768] ─ @ visual.proj [768,512] → [B,512]
                                └─ L2 单位化 → [B,512]
```

**新增代码（L200、L203、L204、L207、L211、L214、L217、L220）**

```python
194    def __call__(self, images):
195        """TODO-06: Return unit-length image vectors; [B,512]."""
196        # Step 1: Build patch/CLS embeddings; [B,50,768]. (provided)
197        x = self.embed(images)
198
199        # Step 2: Normalize the visual tokens before the Transformer. [TODO-06]
200        x = self.pre_norm(x)
201
202        # Step 3: Run all 12 Transformer layers with all image tokens visible. [TODO-06]
203        for block in self.blocks:
204            x = block(x, causal=False)
205
206        # Step 4: Select CLS at token zero; [B,50,768] -> [B,768]. [TODO-06]
207        cls = x[:, 0]
208
209        # Step 5: Normalize CLS, then project into the shared space; [B,512]. [TODO-06]
210        # visual.proj is already [in,out], so do NOT transpose it.
211        output = self.post_norm(cls) @ self.projection
212
213        # Step 6: Sum squared features, then take sqrt for row lengths; [B,1]. [TODO-06]
214        lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))
215
216        # Step 7: Clamp lengths below 1e-12 with boolean indexing. [TODO-06]
217        lengths[lengths < 1e-12] = 1e-12
218
219        # Step 8: Divide each vector by its length using broadcasting; [B,512]. [TODO-06]
220        return output / lengths
```

**L200** `x = self.pre_norm(x)`

- **作用**：在进入 12 层 Transformer 之前，对 50 个 token 各做一次 LayerNorm（对应权重 `visual.ln_pre.weight/bias`），形状仍为 `[B,50,768]`。
- **教学**：50 位参会者入场前先统一着装、把资料整理成同一格式（归一化）；这样第一轮讨论时，不会因为某个 patch 的数值特别大就压过别人。
- **为什么**：ViT 在 patch 投影 + 位置相加之后、第一个 Transformer block 之前有一个 `ln_pre`；这是 checkpoint 训练时的固定结构，跳过或挪位置都会让 12 层的输入分布变掉，后面全错。
- **易错**：忘记加（数值偏差大）；把它和最后的 `ln_post` 混淆——一个在 12 层前对全部 50 个 token，一个在 12 层后只对 CLS。

**L203–L204** `for block in self.blocks:` / `    x = block(x, causal=False)`

- **作用**：依次通过 12 个 `TransformerBlock`（每层 12 头、宽 768、MLP 3072-768）；`causal=False` 表示 50 个 token 两两双向可见，没有掩码。每一层输出仍是 `[B,50,768]`，所以能首尾相接。
- **教学**：50 个人要开 12 轮圆桌会。每一轮每个人都能听到其余 49 人的发言（包括 CLS 和所有 patch）；12 轮之后，0 号座位的主持人已经把整张图的信息汇总到自己身上。
- **为什么**：图像没有时间先后，不需要因果掩码；所有 patch 相互可见才能让"左上角的天空"和"右下角的草地"发生关系。循环次数固定 12，与 `__init__` 中 `range(12)` 建的层数一致。
- **易错**：把 `causal` 写成 `True`（参数默认是 False，漏传也不会报错，但图像变成只看左上的掩码，数值全错）；或者只跑 `self.blocks[0]`。

**L207** `cls = x[:, 0]`

- **作用**：取每个样本的第 0 个 token（CLS）→ `[B,768]`。`:` 保留 batch 维，`0` 取 token 维的第 0 个，剩下的 768 自动保留。
- **教学**：12 轮会议结束，只请 0 号座位的主持人做总结陈词——其他 49 位 patch 的笔记不直接用，因为主持人已经把他们的信息听进去了。
- **为什么**：ViT/CLIP 预训练时就是用 CLS 位置的最终输出去对齐文本的；`embed` 里我们把 CLS 拼在最前面（索引 0），所以这里取 `[:, 0]`。等价写法 `x[:, 0, :]`。
- **易错**：写 `x[0]` 取的是"第一张图的全部 50 个 token"（`[50,768]`），batch 就丢了；写 `x[:, 1]` 取到的是左上角第一个 patch，不是 CLS；用 `x.mean(axis=1)` 平均池化也与参考不符。

**L211** `output = self.post_norm(cls) @ self.projection`

- **作用**：先对 CLS 做 `ln_post`（LayerNorm），再乘 `visual.proj`（形状 `[768,512]`，权重文件里已经是 `[in,out]`，直接乘、不转置），得到 `[B,512]` 的共享空间表示。
- **教学**：主持人整理好思路（post_norm），再用一本"768 种说法 → 512 种通用语言"的词典（visual.proj）翻译成图像和文字都能听懂的通用语。
- **为什么**：768 是图像塔内部宽度，512 是和文本塔对齐的共享空间宽度；只有投到 512 维，才能和文本向量做点积。注意这里的投影矩阵与 `qkv_weight`/`fc` 的存储方向相反（注释特意写了 `do NOT transpose`），是最容易在面试里被抓住的细节。
- **易错**：写成 `self.projection.T`（`[512,768]`，`[B,768] @ [512,768]` 直接报错）；把 `post_norm` 放在投影之后（`[B,512]` 的 LN 权重是 768 维，会广播出错或数值不对）；忘了 `post_norm`（误差会超出 5e-4）。

**L214** `lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))`

- **作用**：对 `[B,512]` 的每一行求 L2 范数：先逐元素平方，再沿最后一维（512 个特征）求和，最后开根号，得到 `[B,1]`。`keepdims=True` 让结果保持 `[B,1]`，方便下一步和 `[B,512]` 广播相除。
- **教学**：每个 512 维向量是一支箭，这一步量出每支箭的长度（欧几里得长度），准备把所有箭都削成单位长度。
- **为什么**：归一化分母是 `sqrt(Σ v_i²)`；平方在求和里面（先平方再求和），不能写成 `(sum)**2`；`axis=-1` 是特征维，不是 batch 维。
- **易错**：写成 `np.sqrt(output.sum(axis=-1))`（那是先求和再开根号，大错）；漏 `keepdims` 变成 `[B]`，`[B,512] / [B]` 会广播到列上而不是按行；`axis=0` 会变成对 batch 求范数。

**L217** `lengths[lengths < 1e-12] = 1e-12`

- **作用**：用布尔掩码找出长度小于 `1e-12` 的行，把它们替换成 `1e-12`，防止下一步除以 0 得到 `inf/nan`。`lengths` 是 `np.sqrt` 新建的数组，布尔索引赋值是安全的，不会改到 `output`。
- **教学**：量长度时万一有支箭短到几乎为零（理论上不该出现），也不能拿零当除数；给它设一个"最小长度"地板 1e-12，保证除法总有意义。
- **为什么**：工程上的数值保护，与 LayerNorm 里 `sqrt(var+1e-5)` 同一思想。本项目 10 条向量范数都在 1 附近，这一行实际不会触发，但作为通用代码必须写。
- **易错**：写成 `np.maximum` 当然也可以（结果一样），但若写成 `lengths[lengths == 0] = 1` 只防精确 0、漏掉极小值；或者直接 `output / lengths` 不做保护，遇到全零向量就出 nan。

**L220** `return output / lengths`

- **作用**：`[B,512] / [B,1]` 广播相除，每一行除以自己的长度，得到单位向量 `[B,512]`，即 `||v||₂ = 1`。
- **教学**：把每支箭都削成同样长（长度 1），只保留方向。之后两支箭方向越一致，点积越接近 1——这就是网页上那个"余弦相似度"。
- **为什么**：后续 `similarity` 只做矩阵乘、不再单独除长度，所以单位化必须在这里完成；文本塔在 `text_encoder.py` 末尾也做了同样的事，两边都归一化，点积才是余弦。
- **易错**：把除法写成 `lengths / output`（反了）；在 batch 维或 token 维归一化；忘记文本塔的归一化（已提供，但理解上要两边对称）。

**30 秒讲法**

> 图像塔前半段：embed 得到 50×768 → ln_pre → 12 层双向 Transformer → 只取第 0 个 CLS（B×768）→ ln_post → 乘 visual.proj（768×512，不转置）→ 得到 B×512 → 每行求 L2 范数（平方和开根、keepdims 保持 B×1）→ 布尔索引把过小范数钳到 1e-12 → 逐行相除得到单位向量。最后一步让点积=余弦。

**高频追问**

- **问：为什么图像塔和文本塔都有"post_norm / ln_final"，但位置不一样？** 答：两者都是在各自 Transformer 之后做最后的特征归一化。图像塔只对 CLS 做 `ln_post` 再投影；文本塔是先对全部 77 个 token 做 `ln_final`，再挑 EOT 位置去投影。这是两个塔各自预训练时的结构，必须照权重来。
- **问：为什么 visual.proj 不需要转置，而 qkv 需要？** 答：看权重文件的形状：`qkv_weight` 是 `[2304,768]`（[out,in]），`visual.proj` 是 `[768,512]`（[in,out]）。前者要 `.T` 成 `[768,2304]`；后者已经符合 `x @ W` 的顺序，若再转置就错了。判断依据永远是 shape，不是猜。
- **问：如果输入是一批 10 张图，这里哪些地方用了 batch 维？** 答：embed 的 tile 用 `images.shape[0]`；`x[:, 0]` 保留 B；`output * output` 后 `.sum(axis=-1)` 每行独立；`lengths` 是 `[B,1]`；除法按行广播。所以 B 可以是 1、10 或任意值。

---

### 4.7 TODO-07 · `TextEncoder.__call__`（`text_encoder.py` L24–61，新增 10 行）

> **一句话**：文本 token 经嵌入后过 12 层因果 Transformer，`ln_final` 归一化，找到每个样本的**第一个 EOT（49407）位置**，取出该位置的 512 维向量，经 `text_projection` 投到共享空间，最后单位化（单位化三行是已提供的）。

**形状流**

```
tokens [B,77] int64
  └─ embed() → x [B,77,512]        （查 token_embedding 表 [49408,512] + 位置 [77,512]）
        └─ 12 × TransformerBlock(causal=True) → [B,77,512]   （8 头，每头 64，MLP 2048）
              └─ post_norm (ln_final) → [B,77,512]
                    └─ 找每行第一个 EOT=49407 的位置 → positions [B]
                          └─ np.stack([x[i, pos_i]]) → pooled [B,512]
                                └─ @ text_projection [512,512] → output [B,512]
                                      └─ L2 单位化（已提供 L54–61）→ [B,512]
```

**新增代码（L31、L32、L39–L44、L47、L51）**

```python
24    def __call__(self, tokens):
25        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
26        # Step 1: Look up word vectors and add positions; [B,77,512]. (provided)
27        x = self.embed(tokens)
28
29        # Step 2: Run all 12 Transformer layers, hiding future tokens. [TODO-07]
30        # This actual OpenCLIP tower uses causal attention without a padding mask.
31        for block in self.blocks:
32            x = block(x, causal=True)
33
34        # Step 3: Apply feature normalization to all output tokens; [B,77,512]. (provided)
35        x = self.post_norm(x)
36
37        # Step 4: Locate the first EOT=49407 token for each sample; [B]. [TODO-07]
38        # EOT is the largest token ID; a basic loop also handles EOT inside user text.
39        eot_positions = []
40        for row in tokens:
41            for position, token in enumerate(row):
42                if token == 49407:
43                    eot_positions.append(position)
44                    break
45
46        # Step 5: Slice one EOT vector per sample, then stack; [B,512]. [TODO-07]
47        pooled = np.stack([x[index, position] for index, position in enumerate(eot_positions)])
48
49        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
50        # text_projection is [in,out]; do NOT transpose it.
51        output = pooled @ self.projection
52
53        # Step 7: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
54        squared = output * output
55        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))
56
57        # Step 8: Clamp lengths below 1e-12 with boolean indexing. (provided)
58        lengths[lengths < 1e-12] = 1e-12
59
60        # Step 9: Divide each vector by its length using broadcasting; [B,512]. (provided)
61        return output / lengths
```

**L31–L32** `for block in self.blocks:` / `    x = block(x, causal=True)`

- **作用**：把 `[B,77,512]` 送过 12 层文本 Transformer（每层 8 头、头维 64、MLP 512→2048→512），**每一层都开因果掩码**：第 i 个 token 只能注意位置 0..i。输出仍为 `[B,77,512]`。
- **教学**：读句子是从左往右读的。读第 5 个词时，只能看到第 0～5 个词，不能偷看第 6 个词——就像考试时不能翻到下一页。这样到句尾的 EOT 时，它已经"读完了"前面整句话；同时它看不到后面的 PAD（填充 0）。
- **为什么**：这是该 checkpoint 的原始结构（因果注意力、无 padding mask）。`causal=True` 会把 `scores` 中 query 之后的 key 位置写成 `-1e9`，softmax 后为 0；所以 EOT 位置的输出只依赖 0..EOT，绝不会被后面的 PAD 污染。反过来，EOT 之后的 PAD 位置虽然会注意到 EOT，但我们根本不使用它们的输出，所以无需 padding mask。
- **易错**：写成 `causal=False` 或不传参数——文本塔变双向，EOT 会看到 EOT 之后的 0（PAD），而 PAD 的嵌入和位置向量会改变 EOT 的表示，特征数值直接错；这个错误 shape 完全正常，只能靠对参考发现。

**L39** `eot_positions = []`

- **作用**：准备一个 Python 空列表，用来按样本顺序收集每个样本中第一个 EOT 的位置（0～76 之间的整数）。
- **教学**：发一张空白记分表，每读完一个句子就在上面记一笔："这句话的句号在第几格。"
- **为什么**：batch 里每句话长度不同，EOT 位置也不同（例如 "a panda" 的 EOT 在 5 号位，长句可能在 70 号位或被截断到 76），不能用一个固定位置通吃；需要逐样本找。
- **易错**：把列表定义在循环里面，每次清空，最后只剩一条；或把位置初始化为 76（对短句是错的）。

**L40** `for row in tokens:`

- **作用**：逐个样本遍历；`tokens` 形状 `[B,77]`，每次 `row` 是该样本的 77 个 int64 token id（含 PAD=0）。
- **教学**：把一批句子一句一句拿出来，逐句找它的句号位置。
- **为什么**：`encode()`（已提供）把每条样本都补到 77 个位置，PAD 为 0，EOT=49407 是真实句尾；需要按行处理。
- **易错**：把 `tokens` 当成一维遍历（会遍历到每个标量）；或者用 `tokens[:, -1]` 误以为最后一个位置总是 EOT——短句最后是 0（PAD）。

**L41** `for position, token in enumerate(row):`

- **作用**：从左到右扫描这一行的每个位置，`enumerate` 同时给出下标 `position`（0,1,2,…）和该位置的 token id `token`。
- **教学**：手指从第 0 格开始一格一格向右点，嘴里念"第几格、里面是什么号"。
- **为什么**：要的是"位置"而不是 token 值本身，`enumerate` 一次给全；用 `for position in range(len(row)): token = row[position]` 等价但更啰嗦。
- **易错**：把 `enumerate` 顺序写反成 `token, position`（`position` 会变成 numpy int64 的 token id，后面索引就炸了）。

**L42** `if token == 49407:`

- **作用**：判断当前位置是不是 EOT（`<end_of_text>` 的 id 是 49407，整个词表 49,408 个 id，0 是 PAD，49406 是 SOT）。
- **教学**：看到"句号"就停下来，这个位置就是句子的结尾。
- **为什么**：`encode()` 保证在 token 序列末尾放了 49407（超过 77 截断时还会强制把第 76 位设成 49407），所以每行一定有 EOT；PAD=0 不是 EOT，不会误匹配。注释还提到"EOT 是最大的 token id；基本循环也能处理用户文本里出现 EOT 的情况"——从左侧扫描取第一个，无论 EOT 出现在句中还是句尾都能定位。
- **易错**：写成 `token == 0`（那是 PAD，会把所有短句定位到第一个填充位）；写成 49406（那是 SOT，永远在第一格，相当于每句话都取第一个 token）；或者用 `tokens.argmax(axis=1)` 虽然本词表下也能找到最大 id，但可读性和"处理用户文本里的 EOT"的意图不如显式扫描清晰。

**L43** `eot_positions.append(position)`

- **作用**：把这个样本的 EOT 位置追加到列表末尾；B 个样本循环完后，`eot_positions` 长度为 B，第 i 个元素就是第 i 个样本的 EOT 位置。
- **教学**：在记分表上记下"第 3 句的句号在第 7 格"。
- **为什么**：后面第 47 行要按样本下标 `index` 去取 `eot_positions[index]`，顺序必须和 batch 一致；`append` 在双层循环里每行恰好执行一次（因为下面有 `break`）。
- **易错**：写成 `eot_positions = position`（覆盖成标量，batch>1 全错）；或者把 append 放到 if 外面，导致一行里每个 token 都记一次。

**L44** `break`

- **作用**：找到当前行的第一个 EOT 后立即跳出**内层** `for position` 循环，继续外层 `for row` 的下一个样本。
- **教学**：一句只有一个句号，找到了就翻到下一句，不用再往后看。
- **为什么**：每行只需要一个位置；如果不 break，遇到用户输入里包含多个 `<end_of_text>` 时会追加多个位置，`eot_positions` 长度变成 >B，第 47 行的下标就错位了（甚至索引越界）。它只跳出内层循环，不会影响外层 batch 遍历。
- **易错**：漏掉 `break` 是本节最典型的 bug：短句只有一个 EOT，看起来一切正常；一旦文本里出现第二个 49407（例如截断逻辑或特殊 token），位置列表就多了，报错或错位。另一个错误是用 `return` 代替（会直接结束整个函数）。

**L47** `pooled = np.stack([x[index, position] for index, position in enumerate(eot_positions)])`

- **作用**：`x` 已经是 `ln_final` 后的 `[B,77,512]`。列表推导对每个样本 `index`，用整数二元索引 `x[index, position]` 取出 `[512]` 向量（同时按下标取 batch 和 token，两个轴都被消掉）；`np.stack` 把 B 个 512 维向量沿新轴 0 堆成 `[B,512]`。
- **教学**：拿着记分表，去每个样本对应的"第 pos 格"里把那张 512 维的卡片抽出来，B 张卡片按样本顺序叠成一摞。
- **为什么**：每句话长度不同，所以要 gather（按位置取）而不是统一切片；`np.stack` 会新增一维（B 个 `[512]` → `[B,512]`），而 `np.concatenate` 会拼成一个 `[B*512]` 的长向量，维度就错了。等价的向量化写法是 `x[np.arange(len(eot_positions)), eot_positions]`，结果相同，但列表 + stack 更直观。
- **易错**：写成 `x[:, -1]`（取最后一个位置，短句是 PAD 的向量，错）；写成 `x[position]`（只取第 position 个样本，丢 batch）；用 `np.concatenate` 代替 `np.stack`（形状从 `[B,512]` 变成 `[B*512]`，后面投影报错）；忘记 `x` 已经是 post_norm 之后的（如果先 gather 再 post_norm 结果一样，但这里照骨架顺序）。

**L51** `output = pooled @ self.projection`

- **作用**：`[B,512] @ [512,512] → [B,512]`，把池化后的句子向量投到与图像共享的 512 维空间。`text_projection` 在权重文件里就是 `[in,out]`，直接乘，不转置。
- **教学**：把"主持人听完句子后的总结"再翻译成图像和文字都能听懂的通用语言（和图像塔的 visual.proj 是同一门通用语的两种翻译）。
- **为什么**：文本塔内部宽 512，`text_projection` 是 CLIP 训练时学出来的线性投影（虽然这里输入输出都是 512，但语义上它负责对齐到图像空间；不能因为形状是方阵就认为可以省掉）。紧随其后的已提供代码 L54–61 做 L2 单位化：`squared = output*output`，`lengths = sqrt(sum(..., keepdims=True))`，`lengths[lengths<1e-12]=1e-12`，`return output / lengths`。
- **易错**：加 `.T`（方阵不报错，但数值全错——最危险的错误）；误以为投影可以省略（省掉后方阵也乘得动，但特征不在同一空间，相似度全乱）；忘记后面的单位化是已提供的、不要重复写或删除。

**30 秒讲法**

> 文本塔：embed 后 `[B,77,512]` → 12 层 `causal=True`（第 i 个词只看 0..i，所以末尾 EOT 看完整句，也看不到后面的 PAD）→ `ln_final` 对全部 token 归一化 → 每行从左到右找第一个 49407，用循环 + break 记下位置 → `x[i, pos_i]` 取 512 维向量并 `np.stack` 成 `[B,512]` → 乘 `text_projection`（[in,out] 不转置）→ 已提供的范数归一化得到单位向量。两个塔最后都落在同一个 512 维单位球面上。

**高频追问**

- **问：为什么用 EOT 位置而不是最后一个位置？** 答：短句会被 padding 补到 77，最后一个位置是 PAD 0，不是有效 token；EOT 是模型训练时用来代表整句的固定位置（因果注意力让 EOT 汇总前面所有词）。如果用最后一个位置，短句结果全是 PAD 的嵌入，完全错。
- **问：为什么不用平均池化？** 答：这个模型的权重是按 EOT pooling 训练的（CLIP 原始实现以及该 OpenCLIP 微调权重都是 `argmax(tokens == EOT)` 取特征），换成平均池化与训练方式不一致，且 `eot` 的语义信息会被 PAD 平均稀释；参考特征也会对不上。
- **问：没有 padding mask 为什么没事？** 答：分两个方向看：① 我们最终只取 EOT 的输出，EOT 在因果掩码下只能看 0..EOT，它后面的 PAD 对它零影响；② EOT 之后的 PAD 位置会注意到 EOT，但它们的输出被丢弃。所以不需要额外的 key padding mask；如果某天要取 PAD 位置或做双向文本编码，就必须加 padding mask 了。
- **问：如果输入超过 77 个 token 呢？** 答：`encode()` 里 `ids = ids[:77]; ids[-1] = 49407`，保留前 76 个 token，把第 76 位强制设为 EOT；这样超长文本仍有一个有效的句尾位置可池化，只是被截断了内容。这是 `preprocess_text.py` 已提供的逻辑，面试时能说出"截断并保证末尾 EOT"会加分。
- **问：`x[index, position]` 为什么不用 `x[index][position]`？** 答：两者结果一样；前者是 NumPy 的"整数数组式索引"，一次按下标取两个轴；后者先切出 `[77,512]` 再取行。前者更简洁，也少一次临时切片。

---

### 4.8 TODO-08 · `CLIP.similarity`（`clip.py` L34–40，新增 1 行）

> **一句话**：把 `[N,512]` 的图像向量与 `[M,512]` 的文本向量两两做点积，返回 `[N,M]` 的余弦相似度矩阵。

**形状流**

```
images [N,512]  @  texts.T [512,M]  →  [N,M]
第 (i,j) 个元素 = images[i] · texts[j] = cos(图片 i, 文本 j)   （两边都已单位化）
```

**新增代码（L40）**

```python
34    def similarity(self, images, texts):
35        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
36        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
37        transposed = texts.T
38
39        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
40        return images @ transposed
```

**L40** `return images @ transposed`

- **作用**：矩阵乘法：`[N,512] @ [512,M] → [N,M]`。结果第 (i,j) 项是第 i 张图的向量与第 j 段文本的向量的点积。由于两边都 L2 单位化过，点积就是余弦相似度，越大越相似。
- **教学**：N 张图片和 M 段文字排成两排，一次"全员两两比对"：每张图跟每段文字对一遍，把相同位置上的 512 个数相乘再相加，填进 N 行 M 列的分数表。视频里网页点一次「开始检索」，做的就是这样一张表（只有一行或一列，因为查询只有 1 个）。
- **为什么**：`images` 的最后一维是 512，`texts.T` 是 `[512,M]`，正好能相乘；用一次 `@` 而不是两层 Python 循环，既简洁又能走 BLAS 加速。`transposed = texts.T` 是骨架已提供的，我们只补最后一步。
- **易错**：写成 `images @ texts`（M≠512 时报错；若碰巧 M=512 会静默算错）；写成 `texts @ images.T`（得到转置的 `[M,N]`，行列含义反了，取 top-k 时全错）；在调用前忘了单位化（但本项目两边编码器都归一化，这里不需要也不应该重复归一化）。

**30 秒讲法**

> 两个编码器的输出都已经单位化，所以余弦相似度就是点积。图像是 `[N,512]`，文本是 `[M,512]`，文本转置成 `[512,M]`，一次矩阵乘得到 `[N,M]` 的相似度表。检索时只查一条：文字搜图是 `[N,512] @ [512,1] = [N,1]`，取 `[:,0]` 得 N 个分数；图片搜文是 `[1,512] @ [512,M] = [1,M]`，取 `[0]` 得 M 个分数。网页上的"余弦相似度 0.3169"就是这张表里的一个数。

**高频追问**

- **问：为什么点积就等于余弦？** 答：`a·b = ||a|| ||b|| cosθ`；两边都归一化到 `||a||=||b||=1`，所以 `a·b = cosθ`。我们实测 10 条向量的范数都在 0.9999999～1.0，所以误差在 1e-7 量级。
- **问：为什么不直接用欧氏距离？** 答：对单位向量，`||a-b||² = 2 - 2a·b`，单调等价，排序结果完全一样；但余弦/点积不需要开方，形式更简单，且 CLIP 训练用的就是 scaled cosine logits。也可以说高维空间里欧氏距离容易受尺度影响，余弦只看方向更稳。
- **问：如果 20,000 张图 × 100,000 条文本一次算全矩阵会怎样？** 答：`20,000×100,000 = 2×10⁹` 个数，float32 要 8 GB，没必要且可能爆内存。实际检索是"单查询"：`[N,512] @ [512,1]` 或 `[1,512] @ [512,M]`，结果只是长度 N 或 M 的向量；本机对 20,000 条做一次点积只要约 3 毫秒、排序约 8 毫秒。
- **问：分数范围是 -1 到 1 吗？为什么这里最低也有 0.42？** 答：余弦理论范围 [-1,1]；但 CLIP 训练后图文向量都集中在单位球面的一个窄锥里（称为各向异性/锥形效应），所以随机图文对也常有 0.4～0.6。我们 10 条数据：对角线配对 0.743～0.812，非对角 0.422～0.679。因此解释网页上的 0.31 时要说"它是在 2 万张图里的相对排序第 1"，而不是"31% 匹配"。

---

### 4.9 TODO-09 · `CLIP.contrastive_loss`（`clip.py` L42–72，新增 6 行）

> **一句话**：对一个 batch 的 B 对图文，先算 `[B,B]` 相似度矩阵并乘温度，然后分别按「图找文」（每行）和「文找图」（转置后每行）计算交叉熵，两个方向取平均，返回 Python 浮点数。

**数学公式（写在纸上会很加分）**

对方向矩阵 `S ∈ R^{B×B}`（正确配对都在对角线 `S_ii`）：

```
L_dir = (1/B) Σ_i [ log Σ_j exp(S_ij) − S_ii ]
      = (1/B) Σ_i −log( softmax_j(S_i·)[i] )
L = (L_i2t + L_t2i) / 2
```

减行最大值 `m_i` 后：`log Σ_j exp(S_ij − m_i) − (S_ii − m_i)` 与原式恒等（`m_i` 抵消），这就是代码里 `shifted` 的用法。

**新增代码（L45、L51、L62、L66、L69、L72；其余为已提供）**

```python
42    def contrastive_loss(self, images, texts):
43        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
44        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
45        cosine = self.similarity(images, texts)
46
47        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
48        scale = np.exp(self.weights['logit_scale'])
49
50        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
51        logits = cosine * scale
52
53        # Step 4: Process both retrieval directions (loop scaffold provided).
54        # For either direction, row i's correct candidate is column i.
55        losses = []
56        for direction in (logits, logits.T):
57            # Step 5: Subtract each row's maximum for numerical stability. (provided)
58            row_max = direction.max(axis=1, keepdims=True)
59            shifted = direction - row_max
60
61            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
62            totals = np.exp(shifted).sum(axis=1)
63
64            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
65            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
66            row_losses = np.log(totals) - np.diag(shifted)
67
68            # Step 8: Average row losses for this retrieval direction. [TODO-09]
69            losses.append(row_losses.mean())
70
71        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
72        return float((losses[0] + losses[1]) / 2.0)
```

**L45** `cosine = self.similarity(images, texts)`

- **作用**：调用刚写好的 TODO-08，算出 `[B,B]` 的余弦相似度矩阵：第 i 行是第 i 张图与全部 B 段文本的相似度，第 i 列是第 i 段文本与全部 B 张图的相似度；**正确配对 (i,i) 恰好落在对角线上**。
- **教学**：B 个人（图）和 B 张名片（文）一一对应。把"每个人和每张名片的相似度"填成 B×B 的成绩表；自己那张名片就在对角线上。
- **为什么**：对比学习的关键是"同一 batch 里的其他样本充当反例（负样本）"：对第 i 张图，除了第 i 段文本是正例，其余 B−1 段都是负例；一张表同时容纳了所有正负例分数。`images`、`texts` 形状都是 `[B,512]`，所以结果是方阵 `[B,B]`。
- **易错**：传参顺序反了（`similarity(texts, images)` 会变成 `[B,B]` 的转置，对角线不变但行列意义反了，后续 logits.T 的方向标注会混）；或者把单查询用的 `[:,0]` 切片带进来（这里要的是完整方阵）。

**L51** `logits = cosine * scale`

- **作用**：把 `[B,B]` 的余弦相似度乘以温度系数 `scale = exp(logit_scale) ≈ 100.0000076`，得到 `[B,B]` 的 logits。已提供的 L48 先对可学习参数 `logit_scale`（当前值 4.60517…=ln 100）取 exp。
- **教学**：余弦分数 0.78 和 0.66 只差 0.12，差距不明显；放大 100 倍变成 78 和 66，softmax 的"赢家通吃"就更明显——等于是把放大镜调到一个可学习的倍数（温度）。
- **为什么**：CLIP 的训练目标不是直接用余弦做 softmax，而是用「余弦 × 可学习温度」；温度越大分布越尖锐、越关注难负例。权重文件里存的是对数形式 `logit_scale`，用 `exp` 还原成正的缩放系数；这个参数是训练时学出来的，推理/算损失时要按权重文件的值来。
- **易错**：忘记乘 `scale`（损失数值完全不同，而且与论文/CLIP 目标不一致）；写成 `cosine / scale`（除以 100 会把差距压扁）；对 `scale` 再做一次 exp（已经 exp 过了）。

**L62** `totals = np.exp(shifted).sum(axis=1)`

- **作用**：`shifted` 是 `[B,B]`，逐元素 `exp` 后沿**行方向**（`axis=1`，即候选/列）求和，得到 `[B]` 的 `totals`，其中 `totals[i] = Σ_j exp(S_ij − m_i)`。
- **教学**：对第 i 张图，把 B 段文本的"放大后的匹配热度"全部加起来，得到一个总数，供下一步算"正确选项占多大比例"。
- **为什么**：交叉熵的分母是配分函数 `Z_i = Σ_j exp(S_ij)`；这里已经减过行最大值所以数值安全。方向矩阵来自已提供的循环 `(logits, logits.T)`：对 `logits` 的每一行是"图 i 在 B 段文本里选"，对 `logits.T` 的每一行是"文本 i 在 B 张图里选"，两种方向的行内候选都沿 `axis=1` 排列。
- **易错**：`axis=0`（对列求和，方向错，而且 `np.log(totals)` 与 `np.diag(shifted)` 形状虽然都 `[B]` 能算，但结果是"按列归一化"的损失，数值会偏）；忘记 exp（`totals` 就是负数/原始分数之和，不能取 log）；在已经 `shifted` 的基础上又减一次 max（重复减）。

**L66** `row_losses = np.log(totals) - np.diag(shifted)`

- **作用**：对每个样本，用 `log(Σ_j exp(shifted_ij))` 减去正确配对的对角项 `shifted_ii`，得到该样本的负对数似然 `−log p(correct)`，形状 `[B]`。`np.diag(shifted)` 抽取 `[shifted_00, shifted_11, …, shifted_{B-1,B-1}]`。
- **教学**：`softmax` 里正确选项的概率 = `exp(shifted_ii) / totals[i]`；取负对数 = `log(totals[i]) − shifted_ii`。概率越接近 1，这个值越接近 0；模型把正确项判得越差，惩罚越大。
- **为什么**：`shifted` 减了行最大值 `m_i`，但 `log(sum exp(S_ij − m_i)) − (S_ii − m_i)` 中 `m_i` 抵消，结果与不 shift 完全相同，这是 log-sum-exp 恒等式；`np.diag` 对 `logits` 和 `logits.T` 抽出的对角元是同一组 `S_ii`，所以转置方向里也能直接用。`np.log` 是自然对数（底 e），与 `np.exp` 配对。
- **易错**：写成 `np.log(totals) + np.diag(shifted)`（符号错，损失变小/负）；用 `np.trace` 或 `shifted[0]`（只取一个样本）；用 `np.log10`（底不同，数值差约 2.3 倍）；忘了 `np.diag` 返回的是 `[B]` 与 `totals` 对位。

**L69** `losses.append(row_losses.mean())`

- **作用**：对 B 个样本的损失求算术平均，得到**这一个方向**上的标量损失，追加到 `losses` 列表（循环两圈后列表长度 2）。
- **教学**：B 个人的考试成绩求平均分，作为"图找文"这一科的班级平均损失；接着还要算"文找图"这一科。
- **为什么**：CLIP 的目标是对 batch 内 B 个正样本对取平均；`losses` 在循环外初始化（已提供），每次 append 一个方向的结果，两轮后 `losses[0]` 是图→文，`losses[1]` 是文→图。
- **易错**：用 `extend` 把 B 个值都塞进去（`losses` 会变成长度 B+1 甚至 2B，最后 `losses[0]+losses[1]` 变成两个样本的损失相加）；在循环内重新 `losses = []`（只剩最后一个方向）；用 `sum` 不除 B（损失放大 B 倍）。

**L72** `return float((losses[0] + losses[1]) / 2.0)`

- **作用**：把两个方向的平均损失再取平均，并用 `float()` 转成 Python 原生浮点数返回（`test.py` 用 `math.isfinite(loss)` 检查并打印）。本机实测 `1.2921942470711656e-05`。
- **教学**：两科平均分再平均，得到这个 batch 的总评；两种检索方向一样重要，各占一半。
- **为什么**：对称对比损失（symmetric cross-entropy）要求图文两个方向都受约束：只算图→文会忽略"一段文本能否在 B 张图里找到自己的图"；用 float 转换是为了满足 \"return a Python scalar\" 的约定，也方便 `json`/断言处理。
- **易错**：只返回 `losses[0]`（丢一半监督信号，与参考差 2 倍左右）；返回 `(losses[0]+losses[1])`（未除以 2，数值是参考的 2 倍）；返回 numpy 标量虽然多数地方也能打印，但不符合\"Python scalar\"要求。

**实测数值与解读**

| 方向 | 平均损失 |
|---|---:|
| 图→文（`logits` 每行） | 1.2266e-05 |
| 文→图（`logits.T` 每行） | 1.3578e-05 |
| 对称平均（返回值） | **1.2922e-05** |

为什么这么小？这 10 对是微调后模型筛出来的成功案例：对角线余弦 0.743～0.812，而非对角最高 0.679，乘以 100 后正确项 logits 至少比最强干扰项高 6～12，softmax 正确概率接近 1，`-log(1)≈0`。注意：**这不代表模型在全量数据上都没有损失**，只说明这 10 个精选正样本对非常"容易"。反过来，如果 batch 只有 1 对（B=1），矩阵只有一个元素，softmax 概率恒为 1，损失恒为 0，没有负样本也就没有学习信号——这是很好的面试追问。

**30 秒讲法**

> 先算 `[B,B]` 余弦相似度，乘 `exp(logit_scale)≈100` 得到 logits；然后用同一个循环处理两个方向：logits 每行是"每张图在 B 段文本里挑对的"，logits.T 每行是"每段文本在 B 张图里挑对的"，对角线永远是正确项。每个方向内先减行最大值稳定数值，再 exp、按行求和、取 log，减掉对角线上的正确 logit，得到每行的交叉熵，再对 B 行平均；最后两个方向平均并转成 float。本机返回值 1.2922e-05。

**高频追问**

- **问：为什么损失要算两个方向？只算一个不行吗？** 答：不行（不够）。图→文优化的是"给图找文"，文→图优化的是"给文找图"，两者检索方向不同；只做一个方向，另一半匹配能力没有梯度约束，也不是 CLIP 论文的对称目标。两个方向共享同一个 `[B,B]` 矩阵，只是转置一下，计算成本几乎不增加。
- **问：`np.diag` 对 `logits.T` 为什么还能用？** 答：矩阵转置后对角线元素不变（(Sᵀ)_ii = S_ii），所以正确配对仍然是对角线，`np.diag(shifted)` 两个方向都成立。
- **问：`logit_scale` 为什么存对数值？取值 100 是什么概念？** 答：训练时用 `exp(logit_scale)` 保证温度为正，同时避免对正数做无约束优化；100 意味着相似度差 0.01 就会让 logits 差 1，差 0.1 就翻 10 倍，softmax 相当尖锐。CLIP 原论文可学习温度上限约 100。
- **问：如果两个方向的损失差很多说明什么？** 答：说明两个检索方向难度不对称（例如某批文本更短/更长、图与文匹配程度不一致）；本机 1.2266e-05 与 1.3578e-05 接近，说明对称性良好。
- **问：如果去掉\"减最大值\"这一步会怎样？** 答：logits 最大约 81，`exp(81) ≈ 1.5e35` 在 float32 里勉强不溢出，但更大或更尖锐的温度就会溢出成 inf，`log(inf)=inf`，损失变 nan；减最大值是数值稳定的标准做法，且不改变数学结果。

---

### 4.10 已提供代码导读（面试也会问「这些是干什么的」）

虽然不计入新增代码，但要能讲清楚整条链路里每一环。按执行顺序：

**① `preprocess_image.py`（已提供）**

- `Image.open(path)` 读图，取 `(width, height)`；短边缩放到 224，长边按同比例缩放（双三次 `BICUBIC`）；再中心裁剪 `224×224`，转 RGB。
- `to_tensor`：`np.array(image, dtype=float32).transpose(2,0,1) / 255` 得到 `[3,224,224]`；减 CLIP 均值 `[0.48145466, 0.4578275, 0.40821073]`、除标准差 `[0.26862954, 0.26130258, 0.27577711]`（各 reshape 成 `[3,1,1]` 广播）；最后 `[None]` 加 batch 轴成 `[1,3,224,224]`。这些常数是 CLIP 训练时的标准化参数，换掉数值会整体偏。

**② `preprocess_text.py`（已提供）**

- 初始化：用 256 个字节值构造 `byte_encoder`（把不能直接显示的字节映射成可打印 Unicode 字符，保证 BPE 可逆），再用 48,894 个 merges 建 `vocab`（最终 49,408 个 token）和 `ranks`（合并优先级）。
- `clean`：HTML 反转义、弯引号/连字符合并、全角转半角、NFC、转小写、压缩空白。
- `tokenize`：手写等价于 CLIP 的正则：按空白切，识别特殊串与缩写（`'s`、`'t` 等），字母连读、数字单独、其余符号成词。支持 Unicode（中文/emoji 会按字节处理，但模型是英文训练的，中文检索效果差）。
- `bpe`：对一个词的字符序列，每轮找 rank 最小的相邻 pair 合并，直到没有可合并 pair 或只剩一个 token，返回子词列表；带缓存 `self.cache`。
- `token_ids`：token → UTF-8 字节 → byte_encoder 映射 → BPE → 查 vocab 得 id 列表。
- `encode`：建 `[B,77]` 全 0（PAD=0）的 int64；每条文本 `ids = [49406] + token_ids + [49407]`；超过 77 截断并强制第 77 位为 49407；写入行首。`__call__` 接受字符串、字符串列表、或带 `caption/headline` 的 dict。

**③ `clip.py` 的 `CLIP.__init__` / 包装方法（已提供）**

- `np.load(path, allow_pickle=False)` 读 `openclip.npz`；`metadata` 用 `json.loads(str(...))` 解析；跳过 `metadata / format_version / bpe_merges` 三个非权重键，其余存进 `self.weights`；用 merges 构造 `PreprocessText`；实例化 `ImageEncoder(self.weights)` 与 `TextEncoder(self.weights)`。
- `encode_image(path)`：`self.image_encoder(self.preprocess_image(path))`，即预处理→图像塔，返回 `[1,512]`。
- `encode_text(text)`：`self.text_encoder(self.preprocess_text(text))`，预处理→文本塔，返回 `[1,512]`（也可传文本列表一次编码多句）。
- `rank(scores)`：`order = list(range(len(scores)))`，按 `-float(scores[index])` 排序（降序），稳定排序保持并列时原顺序，返回 `np.array(order, dtype='int64')`；`order[:5]` 就是 Top-5 索引。

**④ `test.py`（已提供）**

- `Test.__init__`：取脚本同目录的 `demo_data/cases.json`，对 gallery 中 10 张图逐张 `encode_image` 后拼接成 `[10,512]`，10 段 `text` 一次性 `encode_text` 得 `[10,512]`；存 `image_root`。
- `text_to_image(text, top_k=1)`：`scores = similarity(self.images, encode_text(text))[:, 0]`——注意 `encode_text` 返回 `[1,512]`，相似度是 `[10,1]`，取第 0 列得到 `[10]`，再 `results(scores, top_k)`。
- `image_to_text(image, top_k=1)`：`scores = similarity(encode_image(image), self.texts)[0]`——`[1,512] @ [512,10] = [1,10]`，取第 0 行得到 `[10]`。
- `results`：遍历 `rank(scores)[:top_k]`，按下标取 gallery 行，组装 `score/article_id/image/caption/headline/url` 字典列表。
- `show`：`text` 查询打印最相似图片路径；`image` 查询打印 `caption:` 和 `headline:`。
- `interact`：循环读 `input()`；`q/quit/exit` 退出；支持 `text:`、`image:` 前缀；否则若路径存在当图片查询，否则当文本查询；返回结果展示，若指定 `--output` 还调用 `save`（按名次存 `01.jpg…`、`01.txt…` 和 `results.json`）。
- `run`（`--check`）：用 `reference.npz` 校验：`tokens` 完全相等、图像/文本特征 `assert_allclose(rtol=5e-4, atol=5e-5)`；计算并打印 `contrastive_loss`；对 10 个 case 逐个计算查询分数、取 Top-1，断言 `article_id` 等于 `expected_article_id`；最后打印 `Passed 10/10 curated examples; ... this is not dataset accuracy.`
- `main`：`argparse` 解析 `--text`、`--image`、`--output`、`--interactive`、`--check`；只带 `--text/--image` 时执行单次查询；都没有或 `--interactive` 时进入交互；顶层 `try/except NotImplementedError` 捕获未完成步骤，打印提示并以退出码 2 结束。

**⑤ `helpers.py`（已提供，本项目未直接 import）**

- 它把 P1 图像编码器会用到的数值原语独立成一份：`LayerNorm`、`GELU`、`attention_weights`、`causal_mask`、`unit_vector`。README 说如果复用自己已完成的 P1 `image_encoder.py`，配套的 `helpers.py` 就是这个版本。本包 `image_encoder.py` 自己定义了同功能的 `LayerNorm` / `GELU` 类，所以不依赖它；面试时如果被问「`helpers.py` 干嘛的」，照此解释即可。

<!-- PART4 -->
---

## 5. 实测结果与自证

> 面试最怕「你说写对了，凭什么？」这一章给你可以直接念、可以当场复现的证据。所有数字都是在本机用交付代码真实跑出来的。

### 5.1 环境与命令

| 项 | 值 |
|---|---|
| 机器 | macOS（Apple Silicon，CPU 推理，无 GPU） |
| Python | 3.14.3（项目 venv） |
| NumPy | 2.5.4 |
| Pillow | 12.3.0 |
| 运行目录 | `final project/project4-multimodal/`（`openclip.npz` 指向原权重） |
| 复现命令 | `venv/bin/python -B test.py --check` |

> 注：课程要求 `numpy>=1.24`、`Pillow>=10`；老师原始环境是 Python 3.9.9 + NumPy 1.26.4 + Pillow 9.3.0，同样能过。不同 NumPy 版本的浮点细节可能有 1e-7 量级差异，不影响容差 `rtol=5e-4, atol=5e-5`。

### 5.2 `--check` 原始输出（逐字）

```text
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

退出码 0。`test.py --check` 里的断言顺序是：① 分词 tokens 与参考**完全相等**；② 图像特征和文本特征分别与教师 FP32 参考做 `assert_allclose`；③ 损失有限且非负；④ 十个案例逐一验证 Top-1 的 `article_id`。

### 5.3 关键数字（都是实测）

| 指标 | 实测值 | 含义 |
|---|---|---|
| 分词一致性 | `tokens` 完全相等（10×77 int64） | BPE 预处理与参考零差异 |
| 图像特征最大绝对误差 | **2.7567e-07** | 相对 5e-4 / 5e-5 的容差小两个数量级 |
| 文本特征最大绝对误差 | **1.9372e-07** | 同上 |
| 图像特征范数范围 | 0.9999999 ～ 1.0000000 | 单位化正确 |
| 文本特征范数范围 | 0.99999994 ～ 1.0000000 | 单位化正确 |
| `logit_scale` | 4.605170249938965 | `exp` 后 100.00000762939453 |
| 配对余弦（对角线） | 0.7432 ～ 0.8119 | 同一行图文高度匹配 |
| 非配对余弦（非对角） | 0.4216 ～ 0.6789 | 负样本明显更低 |
| 图→文损失 | 1.2266243e-05 | `logits` 每行交叉熵均值 |
| 文→图损失 | 1.3577641e-05 | `logits.T` 每行交叉熵均值 |
| 对称总损失 | **1.2921942470711656e-05** | 两方向平均 |
| 模型加载 | 0.70 s | 读 577 MB float32 权重 |
| 编码速度 | 单图 0.398 s；单句文本 0.389 s | CPU，纯 NumPy；10 张图 3.84 s、10 句文本（一批）3.78 s |
| 20,000 条 ×512 点积 | 约 0.0031 s | 网页检索打分的核心计算量很小 |
| 20,000 个分数排序 | 约 0.0076 s | `rank` 的 Python 列表排序 |
| 参数量 | 151,277,313（302 个张量，float32 约 577.1 MB） | 与 ViT-B/32 CLIP 规模一致 |

**小实验**：`batch=1` 时 `contrastive_loss` 返回 **0.0**——因为矩阵只有一个元素，softmax 概率恒为 1，`-log 1 = 0`，没有负样本也就没有学习信号。这个例子很适合在面试里说明「对比损失为什么需要 batch 内的负样本」。

### 5.4 与 PPT 上的真实分数互相印证（最有力的证据）

PPT 备注里给了两组真实查询分数；我们的实现算出来几乎逐位相同：

| 查询 | PPT 上的结果 | 本实现实测 |
|---|---|---|
| 文字 `a panda` 搜图 Top-3 | 第 08 行（熊猫）**0.713**；第 05 行（鸟群）0.552；第 07 行（老爷车）0.542 | 熊猫 **0.7133**；鸟群 0.5523；老爷车 0.5419 |
| 上传熊猫图搜文 Top-3 | 第 08 行 `A panda relaxing…` **0.812**；第 02 行（冰淇淋）0.587；第 10 行 0.582 | 熊猫 caption **0.8119**；冰淇淋 0.5867；博物馆 0.5820 |

说明：PPT 里的行号是 1 开始的「Row 08」，对应代码里 0 开始的 `gallery[7]`（我们的熊猫案例 `query_index=7` 或 8，见 `cases.json` 的 `full_gallery_index` 与 `gallery` 顺序）。这种「PPT 与代码互证」比只贴 PASS 截图有说服力得多。

### 5.5 十个案例的 Top-1 / Top-2 与分差

| 案例 | 方向 | 查询内容（简） | Top-1 | Top-2 | 分差 | Top-1 结果 |
|---|---|---|---:|---:|---:|---|
| T2I-01 | 文→图 | Naomi Watts 艺术展 caption | 0.7769 | 0.6603 | 0.1166 | For Naomi Watts, Art Is Like a Tattoo… |
| T2I-02 | 文→图 | Island Pops 冰淇淋 | 0.7938 | 0.6070 | 0.1868 | Celebrating America, Scoop by Frosty Scoop |
| T2I-03 | 文→图 | Mary Todd Lincoln 1863 | 0.7799 | 0.5833 | 0.1966 | Was Mary Todd Lincoln Driven 'Mad'… |
| T2I-04 | 文→图 | Hatch 孕妇装店 | 0.7432 | 0.6370 | 0.1062 | Millennial Moms-to-Be Don't Hide the Bump |
| T2I-05 | 文→图 | 候鸟飞过湿地 | 0.7797 | 0.5764 | 0.2033 | Using the Airbnb Model to Protect the Environment |
| I2T-01 | 图→文 | The Athletic 创始人合影 | 0.7936 | 0.5552 | 0.2384 | The Athletic Lays Off 8 Percent of Staff |
| I2T-02 | 图→文 | 1948 Tucker 48 老爷车 | 0.7899 | 0.6070 | 0.1829 | Weekend Auto Calendar: Pebble, Pebble Everywhere |
| I2T-03 | 图→文 | 成都大熊猫 | 0.8119 | 0.5867 | 0.2252 | In Chengdu, Finding Peace in Parks and Heat in Cuisine |
| I2T-04 | 图→文 | 大都会博物馆米开朗基罗展 | 0.7778 | 0.6239 | 0.1539 | Met Museum Plans Michelangelo Exhibition |
| I2T-05 | 图→文 | 博物馆访客 | 0.7751 | 0.6789 | 0.0962 | Preserving the Past for Museum Visitors of the Future |

**怎么看这张表**：Top-2 是非正确图文对里得分最高的干扰项；分差最小的是 I2T-05 的 0.0962，依然有明显间隔。10/10 全部命中是因为这些案例是教师用微调后模型在全量图库中挑出的成功例，**只用于代码正确性核对，不等于全量准确率**。

### 5.6 命令行演示实录

**文搜图**

```bash
$ python -B test.py --text "a panda"
/Users/mac/.../project4-multimodal/demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
```

**图搜文**

```bash
$ python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
caption: A panda relaxing at the Chengdu Research Base of Giant Panda Breeding.
headline: In Chengdu, Finding Peace in Parks and Heat in Cuisine
```

**交互模式**（输入 `q` 退出）

```text
正在加载模型和图片库……
直接输入文字，或粘贴图片路径。输入 q 退出。

你 > a panda
/Users/mac/.../demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg

你 > demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
caption: A panda relaxing at the Chengdu Research Base of Giant Panda Breeding.
headline: In Chengdu, Finding Peace in Parks and Heat in Cuisine

你 > q
```

交互模式规则：带 `text:` 前缀强制当文字查询，`image:` 前缀强制当图片；都不带时，如果输入是一个存在的文件路径就当图片，否则当文字。

**导出结果** `--output results`

```text
results/
└── text/                ← 查询类型目录（文字搜图是 text，图片搜文是 image）
    ├── 01.jpg           ← Top-1 图片的副本（按名次命名）
    ├── 01.txt           ← 第一行 caption，第二行 headline
    └── results.json     ← 完整结果列表（score/article_id/image/caption/headline/url）
```

**一个要主动说明的现象**：用 `a person riding a bicycle` 或 `a basketball player` 查学生包时，Top-1 可能是「博物馆访客」或「老爷车」——因为学生包只有 10 张图，里面根本没有自行车/篮球运动员；模型只能在 10 张里挑相对最不违和的。这不是代码错了，恰恰说明「检索结果的好坏取决于候选库」。网页的 20,000 张图库才能体现真实检索能力；同时这也是讲「余弦相似度是相对排序，不是成功率」的好例子。

### 5.7 面试时怎么用这些数字（三句话）

1. 「我用 `python -B test.py --check` 验证：分词和教师参考完全一致，图像特征最大绝对误差 2.76e-07、文本 1.94e-07，损失 1.2922e-05，10 个案例 10/10 通过。」
2. 「PPT 上的 `a panda` 得 0.713、熊猫图搜文得 0.812，我的实现算出来是 0.7133 和 0.8119，可以互相印证。」
3. 「10/10 是精选案例的代码核对，不代表全量准确率；学生包只有 10 张演示图，网页教师端是 20,000 张图 / 100,000 条 caption。」

---

## 6. 面试题库（分五组，速答版）

> 说明：第 4 章每个 TODO 后已有针对性的追问；这里再做一次「全场覆盖」的快速问答，建议挑不熟的记。

### A. 项目与演示（6 题）

1. **Q：用一句话介绍项目四。**
   A：用纯 NumPy 复现微调后 OpenCLIP ViT-B/32 的图文双塔推理与对比损失，并基于 512 维单位向量的余弦相似度做图文互搜。
2. **Q：网页上的「文字搜图」和「上传图片搜文」分别走哪条链路？**
   A：文字：BPE 分词 → 文本塔 → 512 维单位向量 → 与图库 `img_feature[N,512]` 点积 → 排序 → 取回图片；图片：缩放裁剪标准化 → 图像塔（patchify→12 层→CLS→投影→归一化）→ 与图库 `text_feature[M,512]` 点积 → 排序 → 取回已有 caption/headline。
3. **Q：模型是你们训练的吗？**
   A：不是。权重是课程提供的已微调 OpenCLIP；我们实现的是推理前向、相似度、目标函数和检索流程，训练工程不在本包内。
4. **Q：网页上的 caption 是模型生成的吗？**
   A：不是。是图库里保存的原始英文 caption/headline，模型只负责打分检索；网页左栏底部也写明「输出是图库图片与已有英文 caption 的检索结果」。
5. **Q：为什么网页上 `a dog playing on the beach` 的相似度只有 0.31？你的测试里都 0.7 以上。**
   A：两件事不同。网页候选是 20,000 张图/100,000 条 caption，查询也是普通的描述句，0.31 是它在 2 万里排第一的相对分数；学生包 10 条是教师挑出的「微调后高分成功例」，而且是图文原配对比，所以有 0.74～0.81。相似度是匹配程度，不是成功率，不能跨候选集比绝对值。
6. **Q：网页为什么要 8.99 秒？**
   A：8.99 s 是整个请求的端到端耗时（读特征、取回记录、渲染等）；模型计算里单次编码约 0.4 s，20,000×512 点积约 3 ms，排序约 8 ms。所以优化方向在工程链路，不在注意力。

### B. 形状与数据流（8 题）

7. **Q：从一张 224×224 的图到 512 维向量，中间形状怎么变？**
   A：`[B,3,224,224]` → patchify `[B,49,3072]` → 投影 `[B,49,768]` → 拼 CLS `[B,50,768]` → 12 层 `[B,50,768]` → 取 CLS `[B,768]` → 投影 `[B,512]` → 单位化 `[B,512]`。
8. **Q：一句话从字符串到 512 维向量呢？**
   A：BPE → `[B,77]` int64（SOT 49406 / EOT 49407 / PAD 0）→ 查表+位置 `[B,77,512]` → 12 层因果 `[B,77,512]` → ln_final → 取第一个 EOT `[B,512]` → text_projection `[B,512]` → 单位化。
9. **Q：`qkv` 一次投影的形状是什么？**
   A：图像 `[B,L,768] @ [768,2304] + [2304] → [B,L,2304]`；文本 `[B,L,512] @ [512,1536] → [B,L,1536]`；然后切三份各 D。
10. **Q：注意力分数矩阵什么形状？每个数含义？**
    A：`[B,H,L,L]`。`scores[b,h,i,j]` 是第 b 个样本第 h 头中第 i 个 token 作为 query 对第 j 个 key 的缩放点积（缩放 1/8）。
11. **Q：`split_heads` 之后为什么是 `[B,H,L,64]`，不是 `[B,L,H,64]`？**
    A：要让 H 成为 batch 式前导轴，`@` 才能对每个头独立做 `[L,64]@[64,L]`；如果是 `[B,L,H,64]`，`@` 会作用在最后两维 `[H,64]@[?,?]`，完全不对。
12. **Q：多头拼回去的顺序？**
    A：`context [B,H,L,64]` → transpose(0,2,1,3) → `[B,L,H,64]` → reshape `[B,L,D]`；transpose 是 split 的逆置换（同一个置换），reshape 按 head 0 的 64 维、head 1 的 64 维……顺序拼回。
13. **Q：图像塔和文本塔有什么不同？**
    A：图像：patch 50 tokens，宽 768，12 头，双向无掩码，取 CLS，ln_post 后投影；文本：77 tokens，宽 512，8 头，因果掩码，池化 EOT，先 ln_final 再取 EOT 投影；两者输出都 512 维并单位化。
14. **Q：整套权重里哪些地方要 `.T`，哪些不要？**
    A：QKV/out_proj/fc1/fc2 是 `[out,in]`，都要 `.T`；`visual.proj` `[768,512]` 和 `text_projection` `[512,512]` 是 `[in,out]`，都不转置。Patch 权重在 `__init__` 已从 `[768,3,32,32]` reshape 成 `[768,3072]`，使用时 `.T` 成 `[3072,768]`。

### C. 每个 TODO 的设计动机（10 题）

15. **Q：patchify 为什么不能直接 `reshape(B,49,3072)`？**
    A：224 维要按「块行 7、块内 32」拆，再 transpose 把块行/块列提到通道前，patch 内才是连续的 `3×32×32`；直接 reshape 得到的块是错位的像素集合。
16. **Q：为什么除以 `sqrt(64)`？**
    A：点积方差随维度增长，64 维时除以 8 把分数拉回合理尺度，防止 softmax 过度尖锐/梯度消失；用 `self.head_dim` 而不是硬编码。
17. **Q：为什么 softmax 前要减每行最大值？不减行不行？**
    A：softmax 对每行同时平移不变，减最大值不改变结果但能防止 `exp` 上溢出为 inf/nan；必须按 query 行减，所以 `keepdims=True` 不能省。
18. **Q：TransformerBlock 里为什么归一化两次、残差两次？**
    A：attention 和 MLP 两个子层各自「LN → 子层 → 加回原 x」；LN 稳定分布，残差让梯度直通、每层只学增量，12 层可训练。
19. **Q：MLP 为什么先 4 倍再压回？GELU 能换成 ReLU 吗？**
    A：4 倍宽提供更多非线性表达空间，再线性映射回 D 以做残差；GELU 是该 checkpoint 训练时使用的平滑激活，换成 ReLU 或去掉会偏离参考。
20. **Q：为什么拼 CLS、为什么加位置、位置为什么是加不是拼？**
    A：CLS 是可学习的汇总位（第 0 位），12 层后取它代表全图；位置向量区分 patch 的空间位置，加法保持维度 768 且与训练一致。
21. **Q：文本为什么 causal？EOT 是什么？**
    A：因果掩码让第 i 位只看 ≤i，EOT（49407）在句尾因此能汇总整句，且不会看到 EOT 之后的 PAD；EOT 是训练时指定的句子表示位置。
22. **Q：为什么文本要逐个找 EOT，而不是直接取 `x[:, -1]`？**
    A：短句被补到 77 位，最后一位是 PAD 0，不是 EOT；EOT 位置随文本长度变化，必须逐行找第一个 49407。
23. **Q：图像池化 CLS 和文本池化 EOT 有什么共同点？**
    A：都是在 Transformer 之后挑一个「汇总位」的输出（图像第 0 位，文本第一个 EOT），再做投影和单位化；都是各塔预训练时确定的池化方式。
24. **Q：`similarity` 和 `contrastive_loss` 是什么关系？**
    A：loss 先调用 similarity 得到 `[B,B]` 余弦矩阵，乘温度后当作 logits，在两个方向（矩阵本身和转置）上分别做「对角线为正类」的交叉熵，最后平均。

### D. 损失函数与训练（6 题）

25. **Q：手写 CLIP 对称损失公式。**
    A：（见 4.9 公式）`L = ½[ (1/B)Σ_i log Σ_j exp(s_ij) − s_ii  +  (1/B)Σ_i log Σ_j exp(s_ji) − s_ii ]`，其中 `s = 100·cos`。
26. **Q：为什么要算两个方向？**
    A：图→文（每行：给图挑文）和文→图（转置后每行：给文挑图）是两种检索任务；只算一个方向监督不完整，不符合 CLIP 的对称目标。
27. **Q：`logit_scale` 是干嘛的？为什么是 100？**
    A：可学习的逆温度，存的是对数值（4.60517），`exp` 后约 100；放大余弦差异让 softmax 更尖锐、更关注难负例；100 是训练学出来的值（CLIP 有上限约束）。
28. **Q：为什么损失只有 1.3e-05？说明什么/不说明什么？**
    A：10 对都是微调后模型的高分成功例，正确项余弦 0.74～0.81，乘 100 后领先最佳干扰项 6～24，正确概率接近 1，所以 `-log p` 接近 0。不说明模型在全量数据上无损失，也不说明准确率 100%。
29. **Q：batch=1 时损失是多少？**
    A：0.0。一个候选的 softmax 恒为 1，`-log 1=0`；没有负样本就没有对比学习信号。所以训练时需要足够大的 batch。
30. **Q：减最大值、`log(sum)`、取 `diag`，这几步的数学依据？**
    A：log-sum-exp 恒等式：`log Σ exp(s_ij − m_i) − (s_ii − m_i) = log Σ exp(s_ij) − s_ii = −log softmax_i`；`np.diag` 取正确对 `s_ii`，转置后对角线不变所以两个方向通用。

### E. 工程、验证与诚信（6 题）

31. **Q：怎么证明你的实现是对的？**
    A：`test.py --check` 对教师 FP32 参考逐元素比对（图像误差 2.76e-07、文本 1.94e-07，容差 5e-4/5e-5），tokens 完全相等，loss 1.2922e-05，10 案例 Top-1 全对；且与 PPT 上的 0.713/0.812 互证。
32. **Q：误差 2.76e-07 从哪来？**
    A：纯 float32 的矩阵乘/softmax/LayerNorm 顺序与教师的实现顺序略有差异，浮点舍入造成 1e-7 级误差；如果结构或公式错，误差会是 1e-1 量级，不可能压到 1e-7。
33. **Q：如果 `--check` 报 `NotImplementedError: TODO-05 Step 2` 怎么办？**
    A：`test.py` 顶层捕获 NotImplementedError 会打印「Complete the indicated step…」并以退出码 2 结束，提示的就是第一个没填的步骤；按提示补完后重跑。
34. **Q：从其他目录运行 `test.py` 路径会乱吗？**
    A：不会。模型 `openclip.npz` 和 `demo_data` 都按 `Path(__file__).resolve().parent` 定位；但 `--image` 和 `--output` 这类命令行路径按当前工作目录解析，所以从别处跑时查询图片要写对路径。
35. **Q：为什么 `openclip.npz` 不能换成 P1 的权重文件？**
    A：P1 是仅图像编码器的权重；P4 需要完整微调权重（图像塔 + 文本塔 + logit_scale + BPE merges），缺文本塔无法做文本编码与对比损失。只完成 P1 的同学可以把 P1 的 `image_encoder.py` + `helpers.py` 复制过来复用，但 `openclip.npz` 仍用 P4 的。
36. **Q：如果用中文搜会怎样？网页为什么只让输英文？**
    A：分词器的 `tokenize` 能处理 Unicode（中文按字节切成多个 byte token 走 BPE），不会崩；但该 CLIP 权重是在英文图文对上训练的，中文 token 没有对应的语义对齐，检索质量不可靠。网页提示「英文文字」并给英文示例，是这个原因。

---

## 7. 常见错误对照表（自查用）

| # | 位置 | 错误写法 | 症状 | 正确写法 / 记忆 |
|---|---|---|---|---|
| 1 | patchify L168 | `reshape(B,3,32,7,32,7)` | shape 合法，数值全错 | `reshape(B,3,7,32,7,32)`：块号在前、块内像素在后 |
| 2 | patchify L171 | 漏 transpose 直接 reshape | shape 对，每块混入不相邻像素 | `transpose(0,2,4,1,3,5)` |
| 3 | patchify L174 | 把 49 写成 50 / 3072 写成 768 | shape 错或语义错 | 49=7×7；3072=3×32×32；CLS 在 embed 才加 |
| 4 | split_heads L41 | `reshape(B,H,L,64)` | 头和 token 轴混，数值错 | 先 `[B,L,H,64]`，再 transpose |
| 5 | split_heads L44 | `transpose(0,1,3,2)` | 把 L 和 64 对调，后面 shape 错 | `transpose(0,2,1,3)` |
| 6 | attention L50 | 忘 `.T` | 报 shape 错（非方阵）；方阵（out_proj）不报但全错 | 所有 `[out,in]` 权重都 `.T` |
| 7 | attention L61 | `k.T` | 所有轴反转，shape 乱 | `k.transpose(0,1,3,2)`，只换最后两轴 |
| 8 | attention L64 | 除 `sqrt(768)` 或 `sqrt(50)` | 缩放错，数值偏差超容差 | 除 `sqrt(self.head_dim)`=8 |
| 9 | attention L76 | `scores.max(axis=-1)` 漏 keepdims | 不报错；变成按列减最大，softmax 错 | `keepdims=True` |
| 10 | attention L82 | `weights.sum(axis=-2, ...)` | 按 query 而不是按 key 归一化，错 | `axis=-1, keepdims=True` |
| 11 | attention L91 | 拼头时用 `reshape(B,L,64,H)` | shape 对但头顺序乱 | `reshape(B,L,self.width)`，先 transpose 再拼 |
| 12 | attention L94 | `out_weight` 忘 `.T` | `[768,768]` 不报错，数值全错 | `context @ out_weight.T + out_bias` |
| 13 | block L129/135 | 用 `self.norm1(x)` 覆盖 x 再加残差 | 结构变成 norm 也进主干，数值错 | 残差加**原 x**：`attended = attention(norm1(x)); x = x + attended` |
| 14 | block L132 | 漏传 `causal` | 文本塔变双向，不报错，数值错 | `self.attention(normalized, causal)` |
| 15 | block L144 | 忘 GELU / 换 ReLU | 两层线性退化或分布不对，数值错 | `self.gelu(hidden)`，且用提供的 erf 版 |
| 16 | embed L183 | 把 `patch_weight` 再 transpose/reshape | shape 错或数值错 | `__init__` 已是 `[768,3072]`，直接 `patches @ weight.T` |
| 17 | embed L189 | concat 顺序 `[patches, cls]` 或 axis 错 | CLS 不在第 0 位 / 维度错 | `concatenate([cls, patches], axis=1)` |
| 18 | embed L192 | 漏加 position / 用 concat | 丢位置信息 / 维度变 1536 | 先拼后加：`tokens + self.position` |
| 19 | image call L204 | 传 `causal=True` 或漏传 | 图像被因果掩码，数值错 | `block(x, causal=False)` |
| 20 | image call L207 | `x[:, 1]` 或 `x.mean(axis=1)` | 取到 patch/平均池化，数值错 | 取 CLS：`x[:, 0]` |
| 21 | image call L211 | `@ self.projection.T` 或先投影再 post_norm | 报错或数值错 | `post_norm(cls) @ projection`（[768,512] 不转置） |
| 22 | image call L214 | `np.sqrt(output.sum(-1))` / 漏 keepdims | 算成“和的平方根”或广播错 | `sqrt((output*output).sum(-1, keepdims=True))` |
| 23 | text L32 | `causal=False` | EOT 看到后面 PAD，数值错 | `block(x, causal=True)` |
| 24 | text L42/44 | 找 0（PAD）/ 取最后一位 / 漏 break | 短句取到 PAD；EOT 多时错位 | 从左找第一个 49407，找到 break |
| 25 | text L47 | `np.concatenate` 代替 `np.stack` | 变 `[B*512]`，后面报错 | `np.stack([x[i,pos_i] ...])` → `[B,512]` |
| 26 | similarity L40 | `texts @ images.T` | 得到 `[M,N]`，行列反 | `images @ transposed` → `[N,M]` |
| 27 | loss L51 | 忘乘 scale（或除 scale） | 损失数值不对（非 nan，但目标不同） | `logits = cosine * scale`，scale=exp(logit_scale) |
| 28 | loss L62 | `sum(axis=0)` | 按列归一化，损失偏 | `np.exp(shifted).sum(axis=1)` 每行求和 |
| 29 | loss L66 | `+ np.diag(shifted)` / 用 log10 | 符号错/底不同 | `np.log(totals) - np.diag(shifted)` |
| 30 | loss L72 | 只返回一个方向 / 不除 2 | 损失是参考的一半或 2 倍 | 两方向平均并 `float(...)` |

---

## 8. 现场演示 SOP 与排错

### 8.1 演示前 1 分钟准备

```bash
cd "/Users/mac/WorkBuddy/numpy实验/final project/project4-multimodal"
ls openclip.npz demo_data/images | head          # 确认权重与图片存在（openclip.npz 本地为符号链接）
python -B -c "import numpy, PIL; print(numpy.__version__, PIL.__version__)"
```

**不要**在演示目录留下 `__pycache__`；跑脚本统一加 `-B`。如果要上传 GitHub，不要把 577 MB 的 `openclip.npz`、`demo_data` 里的大文件硬塞进去（见第 10 章）。

### 8.2 推荐演示脚本（约 3 分钟）

| 步骤 | 操作 | 说什么 | 预期结果 |
|---|---|---|---|
| 1 | `python -B test.py --check` | 「先证明实现正确：特征和教师参考对比、损失、10 个案例」 | 12 行 PASS，退出码 0，约 8–9 秒 |
| 2 | `python -B test.py --text "a panda"` | 「文字搜图：文本塔编码查询，和图库 10 张图算余弦，取 Top-1」 | 打印熊猫图片路径 |
| 3 | `python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg` | 「图搜文：图像塔编码，找到图库里对应的已有 caption/headline」 | 打印熊猫 caption 与 In Chengdu 标题 |
| 4 | `python -B test.py`（交互）输入 `a panda`、图片路径、`q` | 「也可以连续查询，`text:`/`image:` 前缀可强制类型」 | 循环输出结果，q 退出 |
| 5 | 口头补充 | 「网页视频里的 20,000 图 / 100,000 caption 是同一套算法换了候选库；PPT 里的 0.713 / 0.812 和我们实测 0.7133 / 0.8119 对得上」 | —— |

### 8.3 只有 1 分钟时

只跑 `--check`，指着最后一行「Passed 10/10 curated examples」和 `loss = 1.2921942470711656e-05` 说明；再口述误差 2.76e-07 / 1.94e-07 与 PPT 互证即可。

### 8.4 排错表

| 现象 | 原因 | 解决 |
|---|---|---|
| 打印「Complete the indicated step, then run test.py again: TODO-0X Step Y」，退出码 2 | 还有 TODO 没填 | 按提示的行补；`grep -rn "NotImplementedError" *.py` 确认清零 |
| `ModuleNotFoundError: No module named 'numpy'` 或 `'PIL'` | 用了系统 python 而不是装了依赖的解释器 | `pip install -r requirements.txt` 或改用项目 venv 的 python |
| `FileNotFoundError: openclip.npz` | 只复制了 py 文件，没保留权重/目录结构 | 把 `openclip.npz` 放回与 `clip.py` 同目录；`demo_data/` 不能拆走 |
| 特征数值偏大/偏小、案例不中 | 常见为漏 `.T`、漏 LN、causal 传错、patchify 顺序错 | 按第 7 章表逐项排查；先跑 `--check` 看是 tokens 不一致还是 embeddings 不一致 |
| `--image` 报找不到文件 | 命令行相对路径按**当前工作目录**解析，不是脚本目录 | 用绝对路径，或先 `cd` 到项目目录再执行 |
| 运行慢（单次 10 秒以上） | 首次加载 577 MB 权重 + 12 层纯 NumPy 计算，属正常；CPU 线程可限 | 设置 `OPENBLAS_NUM_THREADS=4`（`test.py` 已默认）；演示前不必重复启动 |
| 目录里出现 `__pycache__` | 运行时没加 `-B` | 删除后用 `python -B ...` 重跑；提交前确认没有缓存文件 |

---

## 9. 一页速记卡（上台前最后 3 分钟）

### 9.1 九组 TODO 的口诀

| TODO | 口诀（12 字内） | 关键形状 | 关键数字 |
|---|---|---|---|
| 01 patchify | 切 7×7，先块后像素 | `[B,3,224,224]→[B,49,3072]` | 7=224/32，49=7²，3072=3·32² |
| 02 split_heads | 先拆头，再换轴 | `[B,L,D]→[B,L,H,64]→[B,H,L,64]` | 图像 12 头、文本 8 头，每头 64 |
| 03 attention | 投影→分头→缩放→掩码→softmax→加权→拼头 | `[B,H,L,64]→[B,H,L,L]→[B,H,L,64]` | ÷√64，减行最大，axis=-1 |
| 04 block | 两 LN、两残差、一 MLP | `[B,L,D]→[B,L,4D]→[B,L,D]` | 4D：3072 / 2048 |
| 05 embed | patch 投影，前拼 CLS，加位置 | `[B,49,3072]→[B,49,768]→[B,50,768]` | 50=1+49 |
| 06 image call | ln_pre→12 层→CLS→post→proj→归一 | `[B,50,768]→[B,768]→[B,512]` | visual.proj 不转置 |
| 07 text call | 因果 12 层→ln→找首个 EOT→stack→proj | `[B,77,512]→[B,512]→[B,512]` | 49407，causal=True |
| 08 similarity | 图乘文转置，点积即余弦 | `[N,512]@[512,M]→[N,M]` | 已单位化，无需再除范数 |
| 09 loss | 两方向交叉熵，减最大取对角 | `[B,B]→[B]→标量` | exp(logit_scale)≈100，÷2 |

### 9.2 一条线背完整条链路

- **图**：`[B,3,224,224]` → reshape `[B,3,7,32,7,32]` → transpose `[B,7,7,3,32,32]` → reshape `[B,49,3072]` → `@patch_W.T` `[B,49,768]` → 拼 CLS `[B,50,768]` → `+position` → `pre_norm` → 12×block(False) → `x[:,0]` `[B,768]` → `post_norm` → `@proj` `[B,512]` → `/lengths`。
- **文**：`tokens [B,77]` → `embed` `[B,77,512]` → 12×block(True) → `post_norm` → 找首个 49407 → `stack([x[i,pos_i]])` `[B,512]` → `@text_projection` `[B,512]` → `/lengths`（后三行已给）。
- **算**：`images @ texts.T` → `[N,M]`；`rank` 降序取 Top-K；`cosine*scale` → 双向交叉熵 → 平均 → `float`。

### 9.3 必须记住的 8 个数字

`151,277,313` 参数 · `49,408` 词表 · `77` 上下文 · `49406/49407/0` SOT/EOT/PAD · `50=49+1` 视觉 token · `√64=8` 缩放 · `exp(4.60517)≈100` 温度 · `2.76e-07 / 1.94e-07` 误差 · `1.2922e-05` 损失 · `10/10` 案例。

### 9.4 面试收尾三句

1. 「这个项目让我理解了对比学习：不靠人工标类别，而是让配对的图文在 512 维单位球面上靠近、不配对的远离。」
2. 「最容易错的是权重的存储方向、因果掩码和数值稳定这几处；我用参考数组和 10 个案例逐层对拍，误差压到 1e-7。」
3. 「学生包只有 10 张演示图，网页是 20,000 图 / 100,000 caption 的教师端；同一套 `similarity + rank`，换成更大的候选库就能支撑真实检索。」

---

## 10. 提交材料清单（对照《提交要求》图）

《提交要求》图里列的要求逐条对应：

| 要求 | 怎么落实 |
|---|---|
| 实验报告 + GitHub 链接 | 报告里放仓库链接（如 `https://github.com/KeseraYoru/project4`）；仓库只放代码、README、报告、小体积演示数据 |
| Less is more，实验报告少于 5 页 | 实验报告单独控制篇幅（建议 ≤4 页）：问题、方法图、关键公式、实测表、结论；本手册是面试/教学用内部资料，不当作报告页数充数 |
| 代码 → PDF | 把 `image_encoder.py`、`text_encoder.py`、`clip.py`、`test.py` 等带行号打印成 PDF 附在报告后或单独上传 |
| README file | 写明环境、安装、运行命令（`--check` / `--text` / `--image` / 交互 / `--output`）、目录结构、预期输出、10 案例说明与「不代表全量准确率」 |
| Sufficient annotations and comments | 保留骨架里的英文 Step 注释；本手册第 4 章可直接抽成中文注释或报告说明；代码不要删原有注释 |
| Code with GitHub | 建议仓库包含：三个补全的 py 文件、`helpers.py`、`preprocess_*.py`、`test.py`、`requirements.txt`、`README.md`、报告 PDF、`.gitignore` |
| Write with Overleaf | 报告用 Overleaf（LaTeX）排版，结构：1 任务与模型 2 方法（数据流图+公式）3 实现要点 4 验证结果（表）5 结论与不足 |
| Excellent results in project 5 | 项目五可延续本项目的编码器/特征库，做更大的图库、可视化分数图（Project 2）或 Web 服务（Project 3 风格） |

**GitHub 仓库注意**：

- 不要提交 `openclip.npz`（577 MB，超过 GitHub 单文件 100 MB 限制，且课程要求不重交权重）；README 说明它由课程发放、放在项目根目录即可。
- 不要提交 `__pycache__/`、`.DS_Store`、`results/` 导出目录。
- 若仓库公开，先确认课程是否允许公开代码；不允许就设为私有并把老师/助教加为 collaborator。
- 提交前本地验证：`git clone` 到临时目录 → 放入权重 → 跑 `python -B test.py --check` → 看是否复现 PASS。

---

## 附录 A：52 行新增代码总清单（按文件与行号）

> 只列替换掉 `NotImplementedError` 的行；上下文见交付文件。可以用 `diff -u 原文件/project4-multimodal-student/image_encoder.py project4-multimodal/image_encoder.py` 复核。

### A.1 `image_encoder.py`（新增 35 行）

**（1）split_heads 与 attention（TODO-02 / TODO-03，共 13 行）**

```python
# L41  (TODO-02 Step 1)
split = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)
# L44  (TODO-02 Step 2)
return split.transpose(0, 2, 1, 3)

# L50  (TODO-03 Step 1)
qkv = x @ self.qkv_weight.T + self.qkv_bias
# L53  (TODO-03 Step 2)
q, k, v = np.split(qkv, 3, axis=-1)
# L61  (TODO-03 Step 4)
k = k.transpose(0, 1, 3, 2)
# L64  (TODO-03 Step 5)
scores = q @ k / math.sqrt(self.head_dim)
# L76  (TODO-03 Step 8)
row_max = scores.max(axis=-1, keepdims=True)
# L79  (TODO-03 Step 9)
weights = np.exp(scores - row_max)
# L82  (TODO-03 Step 10)
probabilities = weights / weights.sum(axis=-1, keepdims=True)
# L85  (TODO-03 Step 11)
context = probabilities @ v
# L88  (TODO-03 Step 12)
context = context.transpose(0, 2, 1, 3)
# L91  (TODO-03 Step 13)
context = context.reshape(x.shape[0], x.shape[1], self.width)
# L94  (TODO-03 Step 14)
return context @ self.out_weight.T + self.out_bias
```

**（2）TransformerBlock（TODO-04，8 行）**

```python
# L129  (TODO-04 Step 1)
normalized = self.norm1(x)
# L132  (TODO-04 Step 2)
attended = self.attention(normalized, causal)
# L135  (TODO-04 Step 3)
x = x + attended
# L138  (TODO-04 Step 4)
normalized = self.norm2(x)
# L141  (TODO-04 Step 5)
hidden = normalized @ self.fc1_weight.T + self.fc1_bias
# L144  (TODO-04 Step 6)
hidden = self.gelu(hidden)
# L147  (TODO-04 Step 7)
projected = hidden @ self.fc2_weight.T + self.fc2_bias
# L150  (TODO-04 Step 8)
return x + projected
```

**（3）patchify / embed / ImageEncoder.__call__（TODO-01 / 05 / 06，14 行）**

```python
# L168  (TODO-01 Step 1)
grid = images.reshape(images.shape[0], 3, 7, 32, 7, 32)
# L171  (TODO-01 Step 2)
grid = grid.transpose(0, 2, 4, 1, 3, 5)
# L174  (TODO-01 Step 3)
return grid.reshape(images.shape[0], 49, 3072)

# L183  (TODO-05 Step 2)
patches = patches @ self.patch_weight.T
# L189  (TODO-05 Step 4)
tokens = np.concatenate([cls, patches], axis=1)
# L192  (TODO-05 Step 5)
return tokens + self.position

# L200  (TODO-06 Step 2)
x = self.pre_norm(x)
# L203–204  (TODO-06 Step 3)
for block in self.blocks:
    x = block(x, causal=False)
# L207  (TODO-06 Step 4)
cls = x[:, 0]
# L211  (TODO-06 Step 5)
output = self.post_norm(cls) @ self.projection
# L214  (TODO-06 Step 6)
lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))
# L217  (TODO-06 Step 7)
lengths[lengths < 1e-12] = 1e-12
# L220  (TODO-06 Step 8)
return output / lengths
```

### A.2 `text_encoder.py`（新增 10 行）

```python
# L31–32  (TODO-07 Step 2)
for block in self.blocks:
    x = block(x, causal=True)

# L39–44  (TODO-07 Step 4)
eot_positions = []
for row in tokens:
    for position, token in enumerate(row):
        if token == 49407:
            eot_positions.append(position)
            break

# L47  (TODO-07 Step 5)
pooled = np.stack([x[index, position] for index, position in enumerate(eot_positions)])

# L51  (TODO-07 Step 6)
output = pooled @ self.projection
```

### A.3 `clip.py`（新增 7 行：similarity 1 行 + loss 6 行）

```python
# L40  (TODO-08 Step 2)
return images @ transposed

# L45  (TODO-09 Step 1)
cosine = self.similarity(images, texts)
# L51  (TODO-09 Step 3)
logits = cosine * scale
# L62  (TODO-09 Step 6)
totals = np.exp(shifted).sum(axis=1)
# L66  (TODO-09 Step 7)
row_losses = np.log(totals) - np.diag(shifted)
# L69  (TODO-09 Step 8)
losses.append(row_losses.mean())
# L72  (TODO-09 Step 9)
return float((losses[0] + losses[1]) / 2.0)
```

> 合计：image_encoder 3+2+11+8+3+8 = 35 行，text_encoder 10 行，clip 1+6 = 7 行，总计 **52 行**。

---

## 附录 B：文件、权重与复现

### B.1 交付文件

| 路径 | 说明 |
|---|---|
| `project4-multimodal/image_encoder.py` | 补全 TODO-01~06（patchify / split_heads / attention / block / embed / 图像前向） |
| `project4-multimodal/text_encoder.py` | 补全 TODO-07（12 层因果编码 + EOT 池化 + 投影） |
| `project4-multimodal/clip.py` | 补全 TODO-08~09（similarity / contrastive_loss），其余已提供 |
| `project4-multimodal/preprocess_image.py`、`preprocess_text.py`、`helpers.py`、`test.py`、`README.md`、`requirements.txt`、`CHECKS.json`、`SOURCE-MANIFEST.json` | 原样复制自学生包，未修改 |
| `project4-multimodal/openclip.npz` | 指向 `原文件/project4-multimodal-student/openclip.npz` 的符号链接（585 MB；若单独打包需复制为真实文件） |
| `project4-multimodal/demo_data/` | 10 张演示图、`cases.json`、`reference.npz`、`data.csv`、`restore_sources/`、`rebuild.py`、`README.md` |
| `面试教学文档/项目四_新增代码逐行详解与面试教学手册.md` / `.html` / `.pdf` / `.docx` | 本文档各格式 |
| `面试教学文档/新增代码.diff` | 与原学生骨架的 unified diff |

### B.2 `openclip.npz` 里的权重键（面试若被问“权重里有什么”）

| 键 | 形状 | 用途 |
|---|---|---|
| `visual.class_embedding` | `[768]` | 图像 CLS token（`__init__` 里 reshape 成 `[1,1,768]`） |
| `visual.conv1.weight` | `[768,3,32,32]` | patch 投影（无 bias；`__init__` reshape 为 `[768,3072]`） |
| `visual.positional_embedding` | `[50,768]` | 图像位置向量（含 CLS 位） |
| `visual.ln_pre.weight/bias` | `[768]` | 进入 12 层前 LN |
| `visual.transformer.resblocks.{0..11}.ln_1/ln_2` | `[768]` | 每层两个 LN |
| `visual.transformer.resblocks.{i}.attn.in_proj_weight/bias` | `[2304,768]` / `[2304]` | QKV 合并投影（[out,in]） |
| `visual.transformer.resblocks.{i}.attn.out_proj.weight/bias` | `[768,768]` / `[768]` | 输出投影（[out,in]） |
| `visual.transformer.resblocks.{i}.mlp.c_fc.weight/bias` | `[3072,768]` / `[3072]` | MLP 第一层 |
| `visual.transformer.resblocks.{i}.mlp.c_proj.weight/bias` | `[768,3072]` / `[768]` | MLP 第二层 |
| `visual.ln_post.weight/bias` | `[768]` | 取 CLS 后 LN |
| `visual.proj` | `[768,512]` | 图像投影到共享空间（[in,out]，不转置） |
| `token_embedding.weight` | `[49408,512]` | 文本词嵌入表 |
| `positional_embedding` | `[77,512]` | 文本位置向量 |
| `transformer.resblocks.{0..11}.*` | 同上，宽 512 | 文本塔 12 层（in_proj `[1536,512]`，MLP `[2048,512]`/`[512,2048]`） |
| `ln_final.weight/bias` | `[512]` | 文本最终 LN |
| `text_projection` | `[512,512]` | 文本投影到共享空间（[in,out]，不转置） |
| `logit_scale` | 标量 float32 | 可学习温度的对数（4.60517025） |
| `bpe_merges` | 48,894 对 | 文本 BPE 合并表（`__init__` 取出传给 `PreprocessText`，不放进 `weights`） |

### B.3 一键复现

```bash
cd "/Users/mac/WorkBuddy/numpy实验/final project/project4-multimodal"
/Users/mac/WorkBuddy/numpy实验/venv/bin/python -B test.py --check
/Users/mac/WorkBuddy/numpy实验/venv/bin/python -B test.py --text "a panda"
/Users/mac/WorkBuddy/numpy实验/venv/bin/python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
```

预期：第一条输出 12 行 PASS 且退出码 0；第二条打印熊猫图片路径；第三条打印熊猫 caption 与 `In Chengdu, Finding Peace in Parks and Heat in Cuisine`。

---

*文档完。面试时如果只记得一句话：**两个塔把图和文字各自压成 512 维单位向量，点积就是余弦相似度；排序取 Top-K；训练目标是让对角线的配对在 100 倍温度下赢过同一 batch 的所有非配对项。***
