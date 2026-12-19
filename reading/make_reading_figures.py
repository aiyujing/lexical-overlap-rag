"""阅读报告用的图，输出到 reading/figs/。

- fig_framework.png：稠密检索 + 重排的流程示意
- fig_sim_matrix.png：一个批次 16 道测试题的 softmax(S/τ)，未微调 vs 微调后
- fig_batch_size.png：批大小实验（需要 results/reading_batch_size.json）

用法：python reading/make_reading_figures.py [framework|sim|batch ...]，不带参数画全部
"""
import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import make_figures as mf  # noqa: E402  复用项目的配色和样式

FIG = ROOT / "reading/figs"
FIG.mkdir(exist_ok=True)
C, INK, INK2, MUTED = mf.C, mf.INK, mf.INK2, mf.MUTED
GROUPS = ["全部"] + mf.GROUPS


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=300)
    plt.close(fig)
    print("  ", name)


def framework():
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, text, color, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=color + "22", ec=color, lw=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.4)

    def arrow(x0, y0, x1, y1, label=None, dy=1.6):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.2))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", fontsize=8, color=MUTED)

    ax.text(1, 37.5, "离线", fontsize=10, color=MUTED, fontweight="bold")
    ax.text(1, 18.5, "在线", fontsize=10, color=MUTED, fontweight="bold")
    ax.plot([0, 100], [21, 21], color=mf.GRID, lw=1, ls="--")

    box(2, 26, 15, 8, "知识库文档", C[2])
    box(23, 26, 15, 8, "切分为段落\n(DPR: 100 词)", C[2])
    box(44, 26, 17, 8, "段落编码器 $E_P$\n(BERT / BGE)", C[0], True)
    box(67, 26, 19, 8, "向量索引\n(FAISS, 最大内积搜索)", C[0])
    arrow(17.8, 30, 22.2, 30)
    arrow(38.8, 30, 43.2, 30)
    arrow(61.8, 30, 66.2, 30)

    box(2, 4, 12, 8, "问题 $q$", C[1])
    box(19, 4, 15, 8, "问题编码器 $E_Q$", C[0], True)
    box(39, 4, 14, 8, "前 $k$ 个候选\n$\\mathrm{sim}=E_Q(q)^\\top E_P(p)$", C[0])
    box(58, 4, 15, 8, "交叉编码器重排\n(可选)", C[3])
    box(78, 4, 19, 8, "阅读器 / 大模型\n生成答案", C[4])
    arrow(14.8, 8, 18.2, 8)
    arrow(34.8, 8, 38.2, 8)
    arrow(53.8, 8, 57.2, 8)
    arrow(73.8, 8, 77.2, 8)
    arrow(76.5, 25.4, 47, 12.8)
    ax.text(66, 16, "检索", fontsize=8.5, color=MUTED)
    save(fig, "fig_framework.png")


def sim_matrix():
    import torch
    from sentence_transformers import SentenceTransformer

    from step5_exp_a_models import BGE_PREFIX

    P = ROOT / "data/processed"
    chunks = [json.loads(l) for l in (P / "chunks.jsonl").open(encoding="utf-8")]
    qs = [json.loads(l) for l in (P / "questions.jsonl").open(encoding="utf-8")]
    idx = {c["id"]: i for i, c in enumerate(chunks)}
    docs = [c["title"] + " " + c["text"] for c in chunks]
    test = [q for q in qs if q["split"] == "test"]

    rng = random.Random(0)  # 固定种子抽 16 道答案段落互不相同的测试题，模拟一个训练批次
    rng.shuffle(test)
    batch, used = [], set()
    for q in test:
        if idx[q["chunk_id"]] not in used:
            batch.append(q)
            used.add(idx[q["chunk_id"]])
        if len(batch) == 16:
            break

    tau = 0.05
    probs, acc = [], []
    for name in ("BAAI/bge-base-zh-v1.5", str(ROOT / "models/bge-base-ft-hardneg")):
        m = SentenceTransformer(name, device="cuda")
        m.half()
        with torch.no_grad():
            Q = m.encode([BGE_PREFIX + q["question"] for q in batch], normalize_embeddings=True, convert_to_tensor=True)
            D = m.encode([docs[idx[q["chunk_id"]]] for q in batch], normalize_embeddings=True, convert_to_tensor=True)
        S = (Q @ D.T).float().cpu().numpy() / tau
        p = np.exp(S - S.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        probs.append(p)
        acc.append(float(np.diag(p).mean()))
        del m
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    for ax, p, title, a in zip(axes, probs, ("未微调 bge-base-zh-v1.5", "微调后（批内 + 难负样本）"), acc):
        ax.grid(False)
        im = ax.imshow(p, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{title}\n对角线平均概率 {a:.2f}", fontsize=10.5)
        ax.set_xlabel("段落 j（本批第 j 道题的正确段落）")
        ax.set_ylabel("问题 i")
        ax.set_xticks(range(0, 16, 3))
        ax.set_yticks(range(0, 16, 3))
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="softmax(S/τ) 概率")
    fig.savefig(FIG / "fig_sim_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("   fig_sim_matrix.png  对角线平均概率", [round(a, 3) for a in acc])


def batch_size():
    res = json.loads((ROOT / "results/reading_batch_size.json").read_text(encoding="utf-8"))
    base = json.loads((ROOT / "results/exp_a.json").read_text(encoding="utf-8"))["bge-base"]
    bs = sorted(res, key=int)
    x = np.arange(len(bs))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    m = [res[b]["summary"]["全部"]["R@1"]["mean"] for b in bs]
    s = [res[b]["summary"]["全部"]["R@1"]["std"] for b in bs]
    ax.errorbar(x, m, yerr=s, color=C[0], lw=2, marker="o", ms=6, capsize=3, mec="#fcfcfb", mew=1.5)
    for xi, yi in zip(x, m):
        ax.text(xi + 0.12, yi - 0.012, f"{yi:.3f}", ha="left", va="bottom", fontsize=8, color=INK2)
    ax.axhline(base["全部"]["R@1"], color=MUTED, ls="--", lw=1)
    ax.text(x[-1], base["全部"]["R@1"] + 0.003, f"未微调 {base['全部']['R@1']:.3f}", ha="right", va="bottom",
            fontsize=8, color=MUTED)
    ax.set_title("全部测试题（568）")
    ax.set_ylabel("R@1")

    ax = axes[1]
    for k, g in enumerate(mf.GROUPS):
        m = [res[b]["summary"][g]["R@1"]["mean"] for b in bs]
        s = [res[b]["summary"][g]["R@1"]["std"] for b in bs]
        ax.errorbar(x, m, yerr=s, color=C[k], lw=2, marker="o", ms=5, capsize=3, mec="#fcfcfb", mew=1.2,
                    label=f"{g}（{res[bs[0]]['runs'][0]['test'][g]['n']} 题）")
        ax.axhline(base[g]["R@1"], color=C[k], ls=":", lw=1)
    ax.set_title("按字面重叠率分组（点线为未微调）")
    ax.set_ylim(0.15, 0.85)
    ax.legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.5, columnspacing=1)
    for a in axes:
        a.set_xticks(x, bs)
        a.set_xlabel("批大小 B（每题 B−1 个批内负样本）")
    save(fig, "fig_batch_size.png")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["framework", "sim", "batch"]
    for name in todo:
        {"framework": framework, "sim": sim_matrix, "batch": batch_size}[name]()
