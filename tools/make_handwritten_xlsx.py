import csv, sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

index_csv, dst = sys.argv[1], sys.argv[2]
wb = Workbook()
ws = wb.active; ws.title = "手写题"
ws.append(["序号", "问题（用你自己的话写）", "备注（可空）"])
for i in range(1, 21):
    ws.append([i, "", ""])
ws.column_dimensions["A"].width = 6
ws.column_dimensions["B"].width = 70
ws.column_dimensions["C"].width = 30
fill = PatternFill("solid", fgColor="FFF2CC")
for c in ws[1]:
    c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDEBF7")
for r in range(2, ws.max_row + 1):
    ws[f"B{r}"].fill = fill
    ws[f"B{r}"].alignment = Alignment(wrap_text=True, vertical="top")
ws.freeze_panes = "A2"

topics = wb.create_sheet("可以问的小节（参考）")
topics.append(["小节"]); topics["A1"].font = Font(bold=True)
seen = []
for r in csv.DictReader(open(index_csv, encoding="utf-8-sig")):
    t = r["标题"].split(" > ")[0]
    if t not in seen:
        seen.append(t); topics.append([t])
topics.column_dimensions["A"].width = 40
wb.save(dst)
print(len(seen), "topics")
