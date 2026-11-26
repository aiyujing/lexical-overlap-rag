import csv, json, sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

hand_csv, chunks_jsonl, spot_csv, dst = sys.argv[1:5]
chunks = {c["id"]: c for c in map(json.loads, open(chunks_jsonl, encoding="utf-8"))}
wb = Workbook()
head = PatternFill("solid", fgColor="DDEBF7")

def style(ws, widths):
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for c in ws[1]:
        c.font = Font(bold=True); c.fill = head
    ws.freeze_panes = "A2"

ws = wb.active; ws.title = "手写题答案段落"
ws.append(["题号", "问题", "答案段落标题", "答案段落内容"])
for i, r in enumerate(csv.DictReader(open(hand_csv, encoding="utf-8-sig")), 1):
    c = chunks[r["答案段落编号"]]
    ws.append([i, r["问题"], c["title"], c["text"]])
style(ws, {"A": 6, "B": 30, "C": 28, "D": 90})

ws2 = wb.create_sheet("抽查补填两题")
ws2.append(["qid", "问题", "段落内容", "答案在段落里吗", "像真人会问的吗"])
for r in csv.reader(open(spot_csv, encoding="utf-8-sig")):
    if r[0] in ("q1196", "q1139"):
        ws2.append([r[0], r[1], r[3], r[4], r[5]])
style(ws2, {"A": 8, "B": 35, "C": 80, "D": 14, "E": 14})
wb.save(dst)
