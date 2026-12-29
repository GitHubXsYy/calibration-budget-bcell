# -*- coding: utf-8 -*-
"""整体框架图（导师 2026-12-01 索要）：序列 + 结构双模态残基级表位预测。

三个面板：
    (a) 整体框架  数据 → ESM-2 序列分支 / ESMFold 结构分支 → 门控残差融合 → 逐残基分类头
    (b) 融合模块   h = h_esm + tanh(alpha) * Head(h_esm, W_s s)，alpha 初值 0（= 纯 ESM 起点）
    (c) 训练与评估协议（内部 / 外部两套口径）

尺寸按 16 cm 版面宽度做（正文插一张），另存 PDF 供论文/邮件直接使用。
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 120,
    "savefig.dpi": 400,
})
SEQ, STR, FUSE, EVAL, CTRL = "#2E5EAA", "#6A4C93", "#C0392B", "#2E7D32", "#3A3A3A"
GREY = "#777777"


def box(ax, x, y, w, h, title, body, color, tsize=8.4, bsize=7.1, lw=0.9, ls="-"):
    """Box whose title/body offsets are converted from font points to data units,
    so the same helper works in panels with different y-scales."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.35",
                                linewidth=lw, linestyle=ls, edgecolor=color,
                                facecolor=color + "12", zorder=2))
    y0, y1 = ax.get_ylim()
    ax_h_in = max(ax.get_position().height * ax.figure.get_figheight(), 1e-6)
    upi = (y1 - y0) / ax_h_in                     # data units per inch
    line = bsize * 1.55 / 72.0 * upi
    if not body:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize,
                weight="bold", color=color, zorder=3)
        return
    if not body:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize,
                weight="bold", color=color, zorder=3)
        return
    title_h = tsize * 1.6 / 72.0 * upi
    ax.text(x + w / 2, y + h - 0.35 * title_h, title, ha="center", va="top",
            fontsize=tsize, weight="bold", color=color, zorder=3)
    # the body is centred in the space that is left under the title, so short
    # bodies in tall boxes and long bodies in short boxes both stay inside
    ax.text(x + w / 2, y + (h - 1.7 * title_h) / 2, body, ha="center", va="center",
            fontsize=bsize, color="#2b2b2b", linespacing=1.5, zorder=3)


def arrow(ax, x1, y1, x2, y2, color=GREY, lw=0.9, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9,
                                 linewidth=lw, color=color, shrinkA=1.5, shrinkB=1.5,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=1))


def group(ax, x, y, w, h, label, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.6",
                                linewidth=1.1, linestyle=(0, (4, 2)), edgecolor=color,
                                facecolor="none", zorder=1))
    ax.text(x + 0.9, y + h - 0.35, label, ha="left", va="top", fontsize=7.6,
            color=color, weight="bold", zorder=3)


# --------------------------------------------------------------------------- (a)
def panel_a(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    ax.set_title("(a) 整体框架：序列模态（ESM-2）+ 结构模态（ESMFold）的残基级表位预测",
                 fontsize=9.6, pad=6, loc="left")

    # 数据
    box(ax, 0.8, 17, 15.5, 26, "数据与标签",
        "BepiPred-3 4072 蛋白\n→ 3256 / 408 / 408\n\n"
        "BepiPred-2 映射集\n→ 同源审计（id≥30%\n 且 qcov≥50%）\n→ strict_v1 外部 178\n\n"
        "标签：大写区 = 表位", CTRL, bsize=6.6)

    # 序列分支
    group(ax, 18.5, 33.5, 39.5, 25.5, "序列模态", SEQ)
    box(ax, 19.3, 36, 18, 19.5, "ESM-2 (650M)",
        "33 层，冻结\n\n逐残基表示\nH_raw ∈ R^(L×1280)\n\n窗口 L ≤ 700", SEQ, bsize=6.9)
    box(ax, 39.5, 36, 17.7, 19.5, "序列主干",
        "Linear 1280→256\n4 头自注意力\n+ 残差 / LN\nFFN(256→512→256)\n+ 残差 / LN\n"
        "H_esm ∈ R^(L×256)", SEQ, bsize=6.9)
    # 结构分支
    group(ax, 18.5, 2.5, 39.5, 25.0, "结构模态", STR)
    box(ax, 19.3, 4.5, 18, 19.5, "ESMFold v1 (3B)",
        "单序列折叠\nprefix 700\n\nPDB 主链坐标\n+ 逐残基 pLDDT\n"
        "（不集成多构象）", STR, bsize=6.9)
    box(ax, 39.5, 4.5, 17.7, 19.5, "结构描述子",
        "8 维 / 残基：\nHSE↑ HSE↓ 接触数\npLDDT RSA SS(3)\n\n"
        "z-score（训练集统计）\nLinear 8→256 → s", STR, bsize=6.9)

    # 融合
    box(ax, 61.5, 8, 18.5, 40, "门控残差融合（核心模块）",
        "H = H_esm\n  + tanh(α) · Head(H_esm, s)\n\n"
        "α 初值 = 0\n\n→ 第 0 步与纯 ESM\n   模型逐位相同\n\n"
        "Head ∈ {concat, cross,\n gate, DCA, BAN}\n\n"
        "α / 门控值可读出\n“模型是否用结构”", FUSE, bsize=6.9)

    # 输出
    box(ax, 83, 19.5, 16, 17.5, "残基级分类头",
        "Linear 256→1\nDropout 0.1\n\nσ(·) → p_i ∈ [0,1]\n\n"
        "阈值 = 验证集\nYouden-J", EVAL, bsize=6.9)

    # 箭头
    arrow(ax, 16.3, 40, 19.3, 44, color=CTRL)          # data -> ESM-2
    arrow(ax, 16.3, 20, 19.3, 16, color=CTRL)          # data -> ESMFold
    arrow(ax, 37.3, 45.7, 39.5, 45.7, color=SEQ)       # esm -> backbone
    arrow(ax, 57.2, 45.7, 61.5, 40, color=SEQ)         # backbone -> fusion
    arrow(ax, 37.3, 14.3, 39.5, 14.3, color=STR)       # fold -> descr
    arrow(ax, 57.2, 14.3, 61.5, 20, color=STR)         # descr -> fusion
    arrow(ax, 80, 28, 83, 28, color=FUSE)              # fusion -> head

    ax.text(50, 0.2, "序列分支 = 与 ESM-only 对照完全相同的骨干；结构分支只经门控残差进入，"
                     "因此“结构有无增益”是单变量对比",
            ha="center", fontsize=6.8, color="#555555", style="italic")


# --------------------------------------------------------------------------- (b)
def panel_b(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    ax.set_title("(b) 融合模块细节：α=0 初始化使起点严格等于 ESM-only 对照，结构只能“被学会使用”",
                 fontsize=9.6, pad=6, loc="left")

    box(ax, 1.0, 16.5, 14, 7.5, "H_esm (L×256)", "", SEQ, tsize=7.8)
    box(ax, 19.5, 16.5, 20, 7.5, "Head(H_esm, s)", "交叉注意力 / 逐通道门控 /\n双向 DCA / 双线性 BAN",
        FUSE, tsize=7.8, bsize=6.5)
    box(ax, 19.5, 5.0, 20, 8.5, "s = Linear(s8)", "8 维结构描述子\nz-score 后线性投影到 256",
        STR, tsize=7.8, bsize=6.5)
    box(ax, 44.5, 16.5, 13, 7.5, "× tanh(α)", "α 初始 0", FUSE, tsize=7.8, bsize=6.5)

    ax.add_patch(Circle((64, 20.2), 2.3, facecolor="white", edgecolor=FUSE, linewidth=0.9, zorder=3))
    ax.text(64, 20.2, "+", ha="center", va="center", fontsize=9, color=FUSE, zorder=4)
    box(ax, 70, 16.5, 17, 7.5, "分类头", "Linear 256→1 → σ", EVAL, tsize=7.8, bsize=6.5)

    arrow(ax, 15.2, 20.2, 19.5, 20.2, color=SEQ)
    arrow(ax, 29.5, 13.7, 29.5, 16.4, color=STR)
    arrow(ax, 39.7, 20.2, 44.5, 20.2, color=FUSE)
    arrow(ax, 57.7, 20.2, 61.5, 20.2, color=FUSE)
    arrow(ax, 66.4, 20.2, 70, 20.2, color=EVAL)
    # 跳连
    ax.plot([8, 8, 64], [24.2, 27.4, 27.4], color=SEQ, linewidth=0.9, zorder=1)
    ax.plot([64, 64], [27.4, 22.6], color=SEQ, linewidth=0.9, zorder=1)
    ax.text(8.6, 26.0, "跳连（恒等）", fontsize=6.6, color=SEQ)

    ax.text(1.0, 0.4,
            "concat 是唯一“不设开关”的写法（先拼接 [H_esm ; s] 再投影；全量 408 蛋白 ΔAUPR −0.021，p<0.001）；"
            "cross / gate / DCA / BAN 各自带 α 门，\n用来区分“融合方式错了”与“结构本身没有增量”——"
            "两种解释都在同一协议下检验过。",
            fontsize=6.8, color="#555555", va="bottom", linespacing=1.5)


# --------------------------------------------------------------------------- (c)
def panel_c(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 24); ax.axis("off")
    ax.set_title("(c) 训练与评估协议（内部一套、外部一套，口径互不混用）",
                 fontsize=9.6, pad=6, loc="left")
    box(ax, 0.8, 1.0, 31, 19, "训练",
        "batch 1 + 梯度累积 16\nAdamW lr 1e-4 / wd 1e-2\nAMP，30–40 epoch\n"
        "按验证 AUC 选 epoch\n3 个随机种子（42/1024/77777）\nens3 = 概率先平均", EVAL, bsize=6.6)
    box(ax, 34.3, 1.0, 31, 19, "内部评估（BepiPred-3）",
        "测试集 408 蛋白 / 307,067 残基\n融合实验：窗口 700 / 175,900 残基\n"
        "AUC / AUPR / 宏 AUC\nF1 / MCC @ Youden-J\n"
        "3 seed 均值与 ens3 分开报", SEQ, bsize=6.6)
    box(ax, 67.8, 1.0, 31, 19, "外部评估（strict_v1）",
        "178 蛋白（同源审计后）\n主表 prefix1023：176 / 62,070\n"
        "阳性率对齐 f1@prev / mcc@prev\n蛋白级配对 bootstrap B=2000\n"
        "对照：BP3 / BP2 / ABCpred / BCEPred", STR, bsize=6.6)


def main():
    fig = plt.figure(figsize=(13.4, 9.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.55, 1.28, 1.0], hspace=0.30,
                          left=0.015, right=0.985, top=0.97, bottom=0.02)
    panel_a(fig.add_subplot(gs[0]))
    panel_b(fig.add_subplot(gs[1]))
    panel_c(fig.add_subplot(gs[2]))
    fig.savefig(OUT / "fig0_framework.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig0_framework.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    for f in ("fig0_framework.png", "fig0_framework.pdf"):
        p = OUT / f
        print(f, p.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
