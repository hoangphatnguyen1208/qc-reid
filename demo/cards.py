"""Intro and outro cards (1600x1000) for the recorded demo."""
import sys
from PIL import Image, ImageDraw, ImageFont

out_intro, out_outro = sys.argv[1], sys.argv[2]
W, H, DARK = 1600, 1000, (18, 60, 71)
f = lambda n, s: ImageFont.truetype("C:/Windows/Fonts/" + n, s)
im = Image.new("RGB", (W, H), DARK)
d = ImageDraw.Draw(im)
d.text((100, 330), "Seeing What the Query Sees", font=f("cambriab.ttf", 76), fill="white")
d.text((100, 440), "Live demo: query-conditioned gallery re-encoding (QC) with the released KPR model", font=f("calibri.ttf", 36), fill=(155, 183, 190))
d.text((100, 500), "Real inference on CPU · Occluded-REID · 1,000 queries × 1,000 gallery images", font=f("calibri.ttf", 30), fill=(155, 183, 190))
d.text((100, 640), "Group 15 · Nguyễn Hoàng Phát · Lê Minh Quí · Nguyễn Minh Khoa", font=f("calibri.ttf", 34), fill="white")
d.text((100, 690), "Computer Vision final project · University of Science, VNU-HCM", font=f("calibri.ttf", 28), fill=(155, 183, 190))
im.save(out_intro)
im = Image.new("RGB", (W, H), DARK)
d = ImageDraw.Draw(im)
d.text((100, 380), "Code, results and this demo app", font=f("cambriab.ttf", 50), fill="white")
d.text((100, 460), "github.com/hoangphatnguyen1208/qc-reid", font=f("cambriab.ttf", 64), fill=(227, 155, 27))
im.save(out_outro)
print("cards ok")
