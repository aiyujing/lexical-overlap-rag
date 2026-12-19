"""第12步（阅读报告用）：批大小对 in-batch negatives 微调的影响。

DPR（Karpukhin et al., 2020）和 C-Pack/BGE（Xiao et al., 2024）都报告：批越大，同批里的错误答案越多，检索越好。
这里在本项目的数据上复现这一点：沿用第6步的普通版微调（无难负样本），只改批大小。

用法：python step12_reading_batch_size.py
输出：results/reading_batch_size.json
"""
import json
import time

import numpy as np

import step6_exp_b_finetune as s6
from step4_baseline import BINS

BATCH_SIZES = [4, 8, 16, 32, 64]


def main():
    chunks = [json.loads(l) for l in (s6.P / "chunks.jsonl").open(encoding="utf-8")]
    qs = [json.loads(l) for l in (s6.P / "questions.jsonl").open(encoding="utf-8")]
    idx = {c["id"]: i for i, c in enumerate(chunks)}
    docs = [c["title"] + " " + c["text"] for c in chunks]
    split = {s: [q for q in qs if q["split"] == s] for s in ("train", "dev", "test")}
    data = (chunks, docs, idx, split["train"], split["dev"], split["test"], None)

    result = {}
    for b in BATCH_SIZES:
        s6.BATCH = b  # make_batches 读的是模块里的 BATCH
        n_steps = len(s6.make_batches(split["train"], idx))
        runs = []
        for seed in s6.SEEDS:
            t0 = time.time()
            ranks, best, log = s6.train_one(False, seed, data)
            res = s6.group_metrics(ranks, split["test"])
            runs.append({"seed": seed, "best_epoch": best["epoch"], "minutes": round((time.time() - t0) / 60, 1),
                         "log": log, "test": res})
            print(f"batch={b} seed={seed}  最佳 epoch={best['epoch']}  R@1={res['全部']['R@1']:.3f}  "
                  f"低重叠 R@1={res[BINS[0][0]]['R@1']:.3f}  用时 {runs[-1]['minutes']} 分钟", flush=True)
        summary = {g: {m: {"mean": float(np.mean([r["test"][g][m] for r in runs])),
                           "std": float(np.std([r["test"][g][m] for r in runs]))}
                       for m in ("R@1", "R@5", "R@10", "MRR")} for g in runs[0]["test"]}
        result[str(b)] = {"steps_per_epoch": n_steps, "summary": summary, "runs": runs}
        (s6.OUT / "reading_batch_size.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")

    print("\n汇总（3 个种子均值±标准差，R@1）")
    for b, r in result.items():
        print(f"  batch {b:>3}  " + "  ".join(f"{g} {s['R@1']['mean']:.3f}±{s['R@1']['std']:.3f}"
                                             for g, s in r["summary"].items()))


if __name__ == "__main__":
    main()
