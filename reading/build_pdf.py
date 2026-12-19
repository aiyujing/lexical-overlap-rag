"""把 reading_report.md 转成 PDF：Markdown → HTML（公式转 MathML）→ Edge 无头打印。

用法：python reading/build_pdf.py "姓名"
输出：reading/reading_report.html、reading/阅读报告.pdf
"""
import html
import re
import subprocess
import sys
from pathlib import Path

import markdown
from latex2mathml.converter import convert

HERE = Path(__file__).resolve().parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
AUTHOR = next((a for a in sys.argv[1:] if not a.startswith("--")), "")

CSS = """
@page { size: A4; margin: 24mm 20mm 20mm 20mm;
  @top-left { content: "%(author)s"; font-size: 9pt; color: #333; border-bottom: 0.6pt solid #000; padding-bottom: 2mm; vertical-align: bottom; }
  @top-center { content: "《机器学习》论文阅读报告"; font-size: 9pt; color: #333; border-bottom: 0.6pt solid #000; padding-bottom: 2mm; vertical-align: bottom; }
  @top-right { content: "2026 年 12 月"; font-size: 9pt; color: #333; border-bottom: 0.6pt solid #000; padding-bottom: 2mm; vertical-align: bottom; }
  @bottom-center { content: counter(page); font-size: 9pt; color: #333; } }
body { font-family: "Times New Roman", "SimSun", "宋体", serif; font-size: 10.5pt; line-height: 1.75; color: #000; }
h1 { font-family: "SimHei", "黑体", sans-serif; font-size: 20pt; text-align: center; font-weight: normal; margin: 18mm 0 14mm; line-height: 1.4; }
h2 { font-family: "SimHei", "黑体", sans-serif; font-size: 13pt; margin: 7mm 0 3mm; font-weight: bold; }
h3 { font-family: "SimHei", "黑体", sans-serif; font-size: 11pt; margin: 5mm 0 2mm; font-weight: bold; }
h4 { font-family: "SimHei", "黑体", sans-serif; font-size: 10.5pt; margin: 4mm 0 1.5mm; font-weight: normal; }
h2, h3, h4 { page-break-after: avoid; break-after: avoid; }
strong, b, th { font-family: "Times New Roman", "SimHei", "黑体", sans-serif; }
p { text-indent: 2em; margin: 0 0 1.5mm; text-align: justify; }
li > p, .meta p, .cap, .tcap, td p { text-indent: 0; }
ol, ul { margin: 1mm 0 2mm; padding-left: 2.2em; }
li { margin-bottom: 1mm; text-align: justify; }
.meta { margin: 0 8%% 8mm; }
.meta p { margin: 1mm 0; }
.meta ol { font-size: 10pt; }
.abstract { margin: 0 0 4mm; font-size: 10pt; }
.abstract p { text-indent: 0; margin-bottom: 3mm; }
img { display: block; margin: 3mm auto 1mm; max-width: 100%%; max-height: 80mm; }
.cap, .tcap { font-size: 9.5pt; line-height: 1.55; margin: 1mm 0 4mm; text-align: justify; }
.tcap { margin: 4mm 0 1.5mm; }
table { border-collapse: collapse; margin: 0 auto 4mm; font-size: 9pt; line-height: 1.45; border-top: 1.2pt solid #000; border-bottom: 1.2pt solid #000; page-break-inside: avoid; }
th { border-bottom: 0.6pt solid #000; padding: 1.2mm 2.2mm; font-weight: bold; }
td { padding: 0.9mm 2.2mm; text-align: center; }
td:first-child, th:first-child { text-align: left; }
.tblock { page-break-inside: avoid; break-inside: avoid; }
.eq { display: flex; align-items: center; margin: 2mm 0 3mm; page-break-inside: avoid; }
.eq .body { flex: 1; text-align: center; }
.eq .no { width: 3em; text-align: right; }
math { font-size: 1.08em; }
a { color: #000; text-decoration: none; }
code { font-family: Consolas, monospace; font-size: 9pt; }
"""


def render_math(text):
    """把 $$...$$ 和 $...$ 换成占位符，返回替换后的文本和占位符表。"""
    store = []

    def block(m):
        body = m.group(1).strip()
        tag = re.search(r"\\tag\{(\d+)\}", body)
        body = re.sub(r"\\tag\{\d+\}", "", body)
        mml = convert(body, display="block")
        no = f"({tag.group(1)})" if tag else ""
        store.append(f'<div class="eq"><div class="body">{mml}</div><div class="no">{no}</div></div>')
        return f"\n\nMATHBLOCK{len(store) - 1}END\n\n"

    def inline(m):
        store.append(convert(m.group(1)))
        return f"MATHINL{len(store) - 1}END"

    text = re.sub(r"\$\$(.+?)\$\$", block, text, flags=re.S)
    text = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", inline, text)
    return text, store


def main():
    src = (HERE / "reading_report.md").read_text(encoding="utf-8")
    if "--draft" not in sys.argv:
        assert "{{" not in src, "报告里还有未填的占位符"
    src = src.replace('<div class="meta">', '<div class="meta" markdown="1">')
    src = src.replace('<div class="abstract">', '<div class="abstract" markdown="1">')
    # 正文里的图用 ![图n](path) 写，转成居中图片，说明文字由后面的 <p class="cap"> 提供
    src = re.sub(r"!\[[^\]]*\]\(([^)]+)\)", r'<img src="\1">', src)
    src, store = render_math(src)
    body = markdown.markdown(src, extensions=["tables", "md_in_html"])
    body = re.sub(r"<p>MATHBLOCK(\d+)END</p>", lambda m: store[int(m.group(1))], body)
    body = re.sub(r"MATHINL(\d+)END", lambda m: store[int(m.group(1))], body)
    # 表题和表格放进同一个不可分页的块，避免表题留在上一页底部
    body = re.sub(r'<p class="tcap">.*?</p>\s*<table>.*?</table>', lambda m: f'<div class="tblock">{m.group(0)}</div>', body, flags=re.S)
    assert body.count("<table>") == 9, "表格数量不对"
    # 图和图注同理
    body = re.sub(r'(?:<p>)?<img src="[^"]+">(?:</p>)?\s*<p class="cap">.*?</p>', lambda m: f'<div class="tblock">{m.group(0)}</div>', body, flags=re.S)
    assert body.count('<div class="tblock"><p><img') + body.count('<div class="tblock"><img') == 8, "有图和图注没包到一起"
    assert "MATH" not in re.sub(r"<math.*?</math>", "", body, flags=re.S), "有公式没替换成功"

    css = CSS % {"author": html.escape(AUTHOR)}
    page = f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{css}</style></head><body>{body}</body></html>'
    out_html = HERE / "reading_report.html"
    out_html.write_text(page, encoding="utf-8")

    out_pdf = HERE / "阅读报告.pdf"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", out_html.as_uri()], check=True, timeout=120)
    print("已生成", out_pdf)


if __name__ == "__main__":
    main()
