import sys, time
from playwright.sync_api import sync_playwright

url, out_dir = sys.argv[1], sys.argv[2]
cases = [
    ("fig12_demo_bm25.png", "有一种网络能直接对图片里每一个小点判断它属于什么类别，它是靠什么办法把缩小后的特征图重新放大到和原图一样大的？", "BM25（关键词匹配）"),
    ("fig13_demo_ft_rerank.png", "有一种网络能直接对图片里每一个小点判断它属于什么类别，它是靠什么办法把缩小后的特征图重新放大到和原图一样大的？", "微调 bge-base + reranker（最好）"),
]
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    pg = b.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1.5)
    for name, q, m in cases:
        pg.goto(url); pg.wait_for_load_state("networkidle")
        pg.get_by_label("问题").fill(q)
        pg.get_by_label("检索方式").click()
        pg.get_by_role("option", name=m).click()
        pg.get_by_role("button", name="提问").click()
        pg.wait_for_function("() => document.body.innerText.includes('得分')", timeout=120000)
        pg.wait_for_function("() => !document.body.innerText.includes('（未勾选') && document.querySelectorAll('.prose').length > 0", timeout=120000)
        time.sleep(8)
        pg.screenshot(path=f"{out_dir}/{name}", full_page=True)
        print("saved", name)
    b.close()
