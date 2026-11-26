"""把 report/report_draft.md 导出成 Word（.docx）。

公式转成 Word 原生公式（OMML），图按 ../figures/ 相对路径嵌入，正文字体设为
宋体 + Times New Roman 小四。需要 pypandoc_binary（自带 pandoc，无需单独安装）。
用法：.venv/Scripts/python.exe -I tools/export_docx.py
"""
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pypandoc

ROOT = Path(__file__).parent.parent
MD = ROOT / "report/report_draft.md"
OUT = ROOT / "report/报告_字面重叠偏差.docx"
REF = Path(__file__).parent / "reference.docx"

# 正文默认字体：西文 Times New Roman，中文宋体，12pt（小四）
FONTS = (
    '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
    'w:eastAsia="宋体" w:cs="Times New Roman"/><w:sz w:val="24"/><w:szCs w:val="24"/>'
)


def build_reference(pandoc: str) -> Path | None:
    """取 pandoc 自带的 reference.docx，改掉默认字体。失败就返回 None（用默认样式）。"""
    raw = subprocess.run(
        [pandoc, "--print-default-data-file", "reference.docx"],
        capture_output=True, check=True,
    ).stdout
    tmp = REF.with_suffix(".orig.docx")
    tmp.write_bytes(raw)

    with zipfile.ZipFile(tmp) as zin:
        names = zin.namelist()
        if "word/styles.xml" not in names:
            tmp.unlink()
            return None
        styles = zin.read("word/styles.xml").decode("utf-8")
        patched, n = re.subn(
            r"(<w:docDefaults>\s*<w:rPrDefault>\s*<w:rPr>)",
            r"\1" + FONTS,
            styles,
            count=1,
        )
        if n == 0:
            tmp.unlink()
            return None
        with zipfile.ZipFile(REF, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in names:
                zout.writestr(item, patched if item == "word/styles.xml" else zin.read(item))
    tmp.unlink()
    return REF


def main():
    pandoc = pypandoc.get_pandoc_path()
    ref = build_reference(pandoc)
    args = ["--toc", "--toc-depth=2", f"--resource-path={MD.parent}"]
    if ref:
        args.append(f"--reference-doc={ref}")
    else:
        print("提示：没能改写 reference.docx 的字体，用 pandoc 默认样式导出")

    # cwd 设为 report/，让 ../figures/ 能解析到
    cmd = [pandoc, MD.name, "-f", "gfm+tex_math_dollars", "-o", str(OUT), *args]
    subprocess.run(cmd, cwd=MD.parent, check=True)

    with zipfile.ZipFile(OUT) as z:
        imgs = [n for n in z.namelist() if n.startswith("word/media/")]
    print(f"已导出 {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.0f} KB，嵌入图片 {len(imgs)} 张)")


if __name__ == "__main__":
    main()
