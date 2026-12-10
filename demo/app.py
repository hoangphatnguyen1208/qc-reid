"""Gradio demo: query-conditioned gallery re-encoding (QC) with the released KPR model, on CPU.

Run:  python app.py   then open http://127.0.0.1:7860
"""
import json
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import qc_demo_core as core

HERE = Path(__file__).resolve().parent
GREEN, RED, GREY = (30, 150, 80), (205, 45, 40), (200, 205, 210)
try:
    FONT = ImageFont.truetype("C:/Windows/Fonts/calibri.ttf", 18)
    BOLD = ImageFont.truetype("C:/Windows/Fonts/calibrib.ttf", 21)
except OSError:
    FONT = BOLD = ImageFont.load_default()

QNAMES = core.QUERY_NAMES
EXAMPLES = json.loads((HERE / "examples.json").read_text()) if (HERE / "examples.json").exists() else []
TW, TH, B, GAP = 72, 216, 4, 10  # tile size, border, gap


def board(rows, pid, n=5):
    """Stack of titled rows of n candidates. Border: green = same identity as the query, red = different."""
    row_h = 30 + TH + 2 * B + 26
    width = n * (TW + 2 * B) + (n - 1) * GAP + 360
    canvas = Image.new("RGB", (width, len(rows) * row_h + 8), "white")
    d = ImageDraw.Draw(canvas)
    for r, (title, items, note) in enumerate(rows):
        y = r * row_h
        d.text((0, y + 4), title, font=BOLD, fill=(18, 60, 71))
        for k, (img, p) in enumerate(items[:n]):
            x = k * (TW + 2 * B + GAP)
            col = GREY if p is None else GREEN if p == pid else RED
            d.rectangle([x, y + 30, x + TW + 2 * B - 1, y + 30 + TH + 2 * B - 1], fill=col)
            canvas.paste(Image.fromarray(img).resize((TW, TH)), (x + B, y + 30 + B))
            if p is not None:
                d.text((x + TW / 2 + B, y + 30 + TH + 2 * B + 3), f"rank {k + 1}", font=FONT, fill=(60, 70, 80), anchor="mt")
        if note:
            d.multiline_text((n * (TW + 2 * B + GAP) + 10, y + 70), note, font=BOLD, fill=(18, 60, 71), spacing=8)
    return canvas


def rank_of(lst, pid):
    for k, (_, p, _) in enumerate(lst):
        if p == pid:
            return k + 1
    return None


def run(name):
    i = QNAMES.index(name)
    r = core.run_query(i)
    pid = r["query_pid"]
    rb, ra = rank_of(r["base"], pid), rank_of(r["qc"], pid)
    fmt = lambda v: str(v) if v else ">20"
    img = board([
        ("1  KPR ranking (stage 1)", [(a, p) for a, p, _ in r["base"]], f"first true match:\nrank {fmt(rb)}"),
        ("3  Candidates as the query sees them (hidden groups erased)", [(e, None) for e in r["erased"]],
         "erased: " + (", ".join(r["hidden"]) or "nothing")),
        ("4  After QC re-ranking (same model, re-encoded)", [(a, p) for a, p, _ in r["qc"]], f"first true match:\nrank {fmt(ra)}"),
    ], pid)
    lines = [
        f"### Query `{name}` (identity {pid})",
        f"**2  Visible body-part groups:** {', '.join(r['visible']) or 'none'}  ",
        f"**Hidden, erased in every candidate:** {', '.join(r['hidden']) or 'none'}  ",
        f"**First true match: rank {fmt(rb)} → rank {fmt(ra)}**  ",
        f"Stage 1: {r['n_gallery']} gallery images ranked in {r['t_stage1'] * 1000:.0f} ms (cached features).  ",
        f"Stage 2: top-{core.TOPK} candidates re-encoded on CPU in {r['t_stage2']:.1f} s.",
    ]
    if r["fallback"]:
        lines.append("\n*Fewer than 2 visible groups: fallback keeps the stage-1 ranking.*")
    return Image.fromarray(r["query_img"]).resize((128, 384)), img, "\n".join(lines)


with gr.Blocks(title="QC demo: Seeing What the Query Sees", theme=gr.themes.Default(primary_hue="teal")) as demo:
    gr.Markdown("## Seeing What the Query Sees: live demo\n"
                "Query-conditioned gallery re-encoding (QC) with the released **KPR** model on Occluded-REID "
                "(1,000 queries, 1,000 gallery images), running on CPU. "
                "Green border = same person as the query, red = a different person.")
    with gr.Row():
        with gr.Column(scale=1, min_width=230):
            choice = gr.Dropdown(choices=EXAMPLES + [n for n in QNAMES if n not in EXAMPLES],
                                 value=EXAMPLES[0] if EXAMPLES else QNAMES[0], label="Occluded query")
            btn = gr.Button("Run KPR + QC", variant="primary")
            qimg = gr.Image(label="Query", height=330, width=130)
            info = gr.Markdown()
        with gr.Column(scale=4):
            res = gr.Image(label="Ranking before and after QC", height=800)
    btn.click(run, inputs=choice, outputs=[qimg, res, info])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, js="() => document.body.classList.remove('dark')")
