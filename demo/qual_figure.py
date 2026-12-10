"""Paper figure: real top-5 before and after QC for a few Occluded-REID queries (computed on CPU).

usage: python qual_figure.py <out.png> query1 query2 ...
"""
import json, sys
from PIL import Image, ImageDraw, ImageFont

out, names = sys.argv[1], sys.argv[2:]
import qc_demo_core as core  # noqa: E402  (overwrites sys.argv)
TW, TH, B, G = 64, 192, 4, 6
GREEN, RED = (30, 150, 80), (205, 45, 40)
font = ImageFont.truetype("C:/Windows/Fonts/times.ttf", 22)
bold = ImageFont.truetype("C:/Windows/Fonts/timesbd.ttf", 22)
cell = TW + 2 * B + G
x_q, x_b = 0, TW + 2 * B + 28
x_a = x_b + 5 * cell + 28
W = x_a + 5 * cell
row_h = TH + 2 * B + 40
img = Image.new("RGB", (W, 34 + len(names) * row_h), "white")
d = ImageDraw.Draw(img)
d.text((x_q, 4), "Query", font=bold, fill="black")
d.text((x_b, 4), "KPR top-5", font=bold, fill="black")
d.text((x_a, 4), "KPR + QC top-5", font=bold, fill="black")
log = []


def tile(a, x, y, col=None):
    if col:
        d.rectangle([x, y, x + TW + 2 * B - 1, y + TH + 2 * B - 1], fill=col)
    img.paste(Image.fromarray(a).resize((TW, TH)), (x + B, y + B))


for k, n in enumerate(names):
    r = core.run_query(core.QUERY_NAMES.index(n))
    y = 34 + k * row_h
    pid = r["query_pid"]
    tile(r["query_img"], x_q, y)
    for j in range(5):
        a, p, _ = r["base"][j]
        tile(a, x_b + j * cell, y, GREEN if p == pid else RED)
        a, p, _ = r["qc"][j]
        tile(a, x_a + j * cell, y, GREEN if p == pid else RED)
    hidden = ", ".join(h.replace("left ", "l.").replace("right ", "r.") for h in r["hidden"]) or "none"
    d.text((x_b, y + TH + 2 * B + 6), f"hidden in query: {hidden}", font=font, fill=(70, 70, 70))
    log.append({"query": n, "pid": pid, "hidden": r["hidden"], "base": [p for _, p, _ in r["base"][:5]],
                "qc": [p for _, p, _ in r["qc"][:5]]})
img.save(out, dpi=(300, 300))
print(json.dumps(log))
