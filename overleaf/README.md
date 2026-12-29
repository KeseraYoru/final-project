# 实验报告源码（Overleaf / XeLaTeX）

本目录是项目四实验报告的 LaTeX 源码，基于深圳大学实验报告模板（SZU Experiment Report Template，原作者 Chao Fan、Kewei Ou）填写完成。

- 主文件：`main.tex`（项目四：NumPy 图文编码与检索）
- 图片：`figs/evidence.png`（由本机实测编码与检索结果绘制的两个面板：(a) `a panda` 在 10 张演示图上的余弦相似度；(b) 10 个案例的 Top-1 与 Top-2 分差）
- 编译产物：仓库根目录 `report.pdf`（共 5 页：封面、3 页正文、批阅页）
- 正文图 1（双塔编码与检索数据流）由 `main.tex` 内的 TikZ 直接绘制，不依赖外部图片
- 在 Overleaf（或本地 XeLaTeX）编译通过，无 Overfull/Undefined 警告

## 在 Overleaf 上使用

1. 新建 Overleaf 项目，上传本目录的 `main.tex` 与 `figs/` 文件夹（或直接上传整个 `overleaf` 目录）。
2. 在 Menu → Compiler 选择 **XeLaTeX**。
3. 重新编译即可得到 PDF。

`main.tex` 优先使用 Overleaf 自带的 `Noto Serif CJK SC` 字体；本地没有该字体时会自动退回 macOS 的 `Songti SC`，两种环境都能编译。正文已控制在 5 页以内（含封面与批阅页）。

## 报告内容结构

1. **Objectives**：复现图像/文本编码器、补全 9 组 TODO、完成图文检索与验证；
2. **Overview**：双塔数据流（图 1，形状标注）与四个 Spot 的职责划分；
3. **Implementations**：缩放点积注意力的关键代码、文本因果编码与 EOT 池化代码、权重方向与对称损失要点；
4. **Results**：`test.py --check` 实测表（表 1）、与课件真实分数的互证、证据图（图 2）；
5. **Discussion**：易错点与关键收获、问题处理、不足与改进、参考资料与素材说明。

## 模板信息

- 模板仓库：https://github.com/ChaoFan996/Experiment-Report-Template-SZU
- 联系人：Chao Fan（chaofan996@szu.edu.cn）、Ting Shu（tingshu@szu.edu.cn）、Kewei Ou（2510673021@mails.szu.edu.cn）
