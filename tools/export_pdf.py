"""把 report/report_draft.md 导出成 PDF（封面 + 目录 + 正文）。

公式转 MathML，图按 ../figures/ 相对路径引入，用 Edge 无头模式打印。
封面和目录单独打印（无页眉页码），正文单独打印（有页眉、页码从 1 开始），最后合并。
目录里的页码取自正文 PDF 中各标题实际所在的页。

用法：.venv/Scripts/python.exe -I tools/export_pdf.py
"""
import html
import re
import subprocess
import tempfile
from pathlib import Path

import markdown
import pymupdf
from latex2mathml.converter import convert

ROOT = Path(__file__).parent.parent
MD = ROOT / "report/report_draft.md"
OUT = ROOT / "report/报告_字面重叠偏差.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

INFO = {
    "课程名称": "机器学习",
    "姓名": "李益同",
    "学号": "20245601",
    "班级": "人工智能2403",
    "指导教师": "曹鹏",
    "日期": "2026 年 12 月",
}
GITHUB = "https://github.com/aiyujing/lexical-overlap-rag"
HEADER_MID = "《机器学习》数据分析项目报告"

BASE_CSS = """
body { font-family: "Times New Roman", "SimSun", "宋体", serif; font-size: 10.5pt; line-height: 1.75; color: #000; }
h1 { font-family: "SimHei", "黑体", sans-serif; font-size: 17pt; text-align: center; font-weight: normal; margin: 0 0 8mm; line-height: 1.5; }
h2 { font-family: "SimHei", "黑体", sans-serif; font-size: 13pt; margin: 7mm 0 3mm; font-weight: bold; }
h3 { font-family: "SimHei", "黑体", sans-serif; font-size: 11pt; margin: 5mm 0 2mm; font-weight: bold; }
h2, h3 { page-break-after: avoid; break-after: avoid; }
p { text-indent: 2em; margin: 0 0 1.5mm; text-align: justify; }
li > p, td p, .cap { text-indent: 0; }
ol, ul { margin: 1mm 0 2mm; padding-left: 2.2em; }
li { margin-bottom: 1mm; text-align: justify; }
blockquote { margin: 2mm 0 2.5mm 2em; padding-left: 3mm; border-left: 2.5pt solid #bbb; color: #222; }
blockquote p { text-indent: 0; }
img { display: block; margin: 3mm auto 1mm; max-width: 100%; max-height: 88mm; }
.cap { font-size: 9.5pt; line-height: 1.55; margin: 1mm 0 4mm; text-align: justify; }
table { border-collapse: collapse; margin: 2mm auto 4mm; font-size: 9pt; line-height: 1.45;
  border-top: 1.2pt solid #000; border-bottom: 1.2pt solid #000; page-break-inside: avoid; }
th { border-bottom: 0.6pt solid #000; padding: 1.2mm 2.2mm; font-weight: bold; }
td { padding: 0.9mm 2.2mm; text-align: center; }
td:first-child, th:first-child { text-align: left; }
strong, b, th { font-family: "Times New Roman", "SimHei", "黑体", sans-serif; }
.eq { display: flex; align-items: center; margin: 2mm 0 3mm; page-break-inside: avoid; }
.eq .body { flex: 1; text-align: center; }
math { font-size: 1.08em; }
a { color: #000; text-decoration: none; word-break: break-all; }
code { font-family: Consolas, monospace; font-size: 9pt; }
.figblock { page-break-inside: avoid; break-inside: avoid; }
"""

BODY_CSS = BASE_CSS + """
@page { size: A4; margin: 24mm 20mm 20mm 20mm;
  @top-left { content: "%(left)s"; font-size: 9pt; color: #333; border-bottom: 0.6pt solid #000; padding-bottom: 2mm; vertical-align: bottom; }
  @top-center { content: "%(mid)s"; font-size: 9pt; color: #333; border-bottom: 0.6pt solid #000; padding-bottom: 2mm; vertical-align: bottom; }
  @top-right { content: "%(right)s"; font-size: 9pt; color: #333; border-bottom: 0.6pt solid #000; padding-bottom: 2mm; vertical-align: bottom; }
  @bottom-center { content: counter(page); font-size: 9pt; color: #333; } }
"""

FRONT_CSS = BASE_CSS + """
@page { size: A4; margin: 24mm 20mm 20mm 20mm; }
.cover { text-align: center; }
.cover .kind { font-family: "SimHei", "黑体", sans-serif; font-size: 20pt; letter-spacing: 0.3em; margin: 34mm 0 14mm; }
.cover .title { font-family: "SimHei", "黑体", sans-serif; font-size: 15pt; line-height: 1.6; margin: 0 6% 22mm; }
.cover table { border: none; margin: 0 auto; font-size: 12pt; line-height: 2.1; }
.cover td { border: none; padding: 0; text-align: left; }
.cover td.k { width: 6em; text-align: justify; text-align-last: justify; }
.cover td.v { padding-left: 1.2em; border-bottom: 0.6pt solid #000; min-width: 16em; }
.cover .link { margin-top: 16mm; font-size: 10.5pt; }
.toc { page-break-before: always; }
.toc h2 { text-align: center; font-size: 14pt; letter-spacing: 0.2em; margin: 4mm 0 6mm; }
.toc ul { list-style: none; margin: 0; padding: 0; font-size: 10.5pt; }
.toc li { margin: 0 0 1.6mm; display: flex; align-items: baseline; line-height: 1.6; }
.toc li.lv3 { padding-left: 2em; font-size: 10pt; }
.toc .t { white-space: nowrap; }
.toc .dots { flex: 1; border-bottom: 0.6pt dotted #999; margin: 0 3px 0.25em; }
.toc .pg { white-space: nowrap; }
"""


def render_math(text):
    """把 $$...$$ 和 $...$ 换成占位符，返回替换后的文本和占位符表。"""
    store = []

    def block(m):
        mml = convert(m.group(1).strip(), display="block")
        store.append(f'<div class="eq"><div class="body">{mml}</div></div>')
        return f"\n\nMATHBLOCK{len(store) - 1}END\n\n"

    def inline(m):
        store.append(convert(m.group(1)))
        return f"MATHINL{len(store) - 1}END"

    text = re.sub(r"\$\$(.+?)\$\$", block, text, flags=re.S)
    text = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", inline, text)
    return text, store


def md_to_html(src):
    src, store = render_math(src)
    body = markdown.markdown(src, extensions=["tables", "md_in_html"])
    body = re.sub(r"<p>MATHBLOCK(\d+)END</p>", lambda m: store[int(m.group(1))], body)
    body = re.sub(r"MATHINL(\d+)END", lambda m: store[int(m.group(1))], body)
    assert "MATH" not in re.sub(r"<math.*?</math>", "", body, flags=re.S), "有公式没替换成功"
    # 图和紧随其后的图注（以"图 N："开头的段落）放进同一个不可分页的块
    body = re.sub(r'<p><img src="[^"]+"></p>\s*(?:<p>图 \d+[：:].*?</p>)?',
                  lambda m: f'<div class="figblock">{m.group(0)}</div>', body, flags=re.S)
    body = body.replace("<p><img", '<p class="imgp"><img')
    return body


def print_pdf(htmlsrc, name, tmpdir):
    """用 Edge 把 HTML 打成 PDF。HTML 放在 report/ 下，让 ../figures/ 的相对路径能用。"""
    src = ROOT / "report" / f".tmp_{name}.html"
    src.write_text(htmlsrc, encoding="utf-8")
    pdf = Path(tmpdir) / f"{name}.pdf"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", src.as_uri()], check=True, timeout=180)
    src.unlink()
    data = pdf.read_bytes()  # 读进内存，免得 PyMuPDF 占着临时文件
    pdf.unlink()
    return pymupdf.open(stream=data, filetype="pdf")


def heading_pages(doc, heads):
    """在正文 PDF 里找每个标题所在的页码（从 1 开始）。找不到就沿用上一个标题的页。"""
    pages, last = [], 1
    for text, _ in heads:
        hit = next((i + 1 for i in range(len(doc)) if doc[i].search_for(text, quads=False)), None)
        last = hit or last
        pages.append(last)
    return pages


def main():
    raw = MD.read_text(encoding="utf-8")
    title = re.match(r"# (.+)", raw).group(1).strip()
    body_md = raw.split("\n", 1)[1]

    heads = [(m.group(2).strip(), len(m.group(1)))
             for m in re.finditer(r"^(#{2,3}) (.+)$", body_md, flags=re.M)]

    body_html = md_to_html(body_md)
    css = BODY_CSS
    for k, v in (("%(left)s", f"{INFO['姓名']}　{INFO['学号']}"), ("%(mid)s", HEADER_MID),
                 ("%(right)s", INFO["日期"])):
        css = css.replace(k, html.escape(v))
    page = f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{css}</style></head><body>{body_html}</body></html>'

    with tempfile.TemporaryDirectory() as tmp:
        body_doc = print_pdf(page, "body", tmp)
        pages = heading_pages(body_doc, heads)

        rows = "".join(f'<tr><td class="k">{html.escape(k)}</td><td class="v">{html.escape(v)}</td></tr>'
                       for k, v in INFO.items())
        items = "".join(
            f'<li class="lv{lv}"><span class="t">{html.escape(t)}</span>'
            f'<span class="dots"></span><span class="pg">{p}</span></li>'
            for (t, lv), p in zip(heads, pages))
        front = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{FRONT_CSS}</style></head><body>
<div class="cover"><div class="kind">项目报告</div><div class="title">{html.escape(title)}</div>
<table>{rows}</table>
<div class="link">GitHub 链接：{html.escape(GITHUB)}</div></div>
<div class="toc"><h2>目　录</h2><ul>{items}</ul></div></body></html>"""
        front_doc = print_pdf(front, "front", tmp)

        out = pymupdf.open()
        out.insert_pdf(front_doc)
        out.insert_pdf(body_doc)
        off = len(front_doc)
        out.set_toc([[1, "封面", 1], [1, "目录", 2]] +
                    [[lv - 1, t, p + off] for (t, lv), p in zip(heads, pages)])
        out.save(OUT, deflate=True, garbage=3)
        print(f"已生成 {OUT}（封面和目录 {len(front_doc)} 页，正文 {len(body_doc)} 页）")


if __name__ == "__main__":
    main()
