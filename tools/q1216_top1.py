"""补第8章表格里 bge-base 原版对 q1216 排第一的段落（当时只存了重排后的结果）。

编码方式和 step5 完全一致：段落用 标题+正文，问题加 bge 前缀，fp16，max_seq_length=512。
正确段落的名次应为 15，与报告第8章一致，可作为设置是否对齐的校验。
用法：.venv/Scripts/python.exe -I tools/q1216_top1.py
"""
import json
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent.parent
P = ROOT / "data/processed"
BGE_PREFIX = "为这个句子生成表示以用于检索相关文章："
QID = "q1216"

chunks = [json.loads(l) for l in (P / "chunks.jsonl").open(encoding="utf-8")]
qs = [json.loads(l) for l in (P / "questions.jsonl").open(encoding="utf-8")]
q = next(x for x in qs if x["qid"] == QID)
docs = [c["title"] + " " + c["text"] for c in chunks]

model = SentenceTransformer("BAAI/bge-base-zh-v1.5", device="cuda", model_kwargs={"torch_dtype": torch.float16})
model.max_seq_length = 512
D = model.encode(docs, normalize_embeddings=True, batch_size=32)
Q = model.encode([BGE_PREFIX + q["question"]], normalize_embeddings=True, batch_size=1)
s = (Q @ D.T)[0]

order = s.argsort()[::-1]
gold = next(i for i, c in enumerate(chunks) if c["id"] == q["chunk_id"])
rank = int((order == gold).nonzero()[0][0]) + 1

print(f"问题 {QID}（重叠率 {q['overlap']:.2f}）：{q['question']}")
print(f"正确段落：{chunks[gold]['title']}（{q['chunk_id']}），名次 {rank}")
print("\n前 5 名：")
for n, i in enumerate(order[:5], 1):
    print(f"  {n}. {chunks[i]['title']}  (sim {s[i]:.3f})")
