import csv, sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

src, dst = sys.argv[1], sys.argv[2]
rows = list(csv.reader(open(src, encoding="utf-8-sig")))
wb = Workbook(); ws = wb.active; ws.title = "抽查"
for r in rows: ws.append(r)
widths = [8, 40, 22, 80, 14, 14, 25]
for i, w in enumerate(widths):
    ws.column_dimensions[chr(65 + i)].width = w
for row in ws.iter_rows():
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
for c in ws[1]:
    c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDEBF7")
fill = PatternFill("solid", fgColor="FFF2CC")
for r in range(2, ws.max_row + 1):
    ws[f"E{r}"].fill = fill; ws[f"F{r}"].fill = fill
    ws[f"E{r}"].alignment = ws[f"F{r}"].alignment = Alignment(horizontal="center", vertical="top")
dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
ws.add_data_validation(dv); dv.add(f"E2:F{ws.max_row}")
ws.freeze_panes = "B2"
wb.save(dst)
print(ws.max_row - 1, "rows")
