"""Record the running Gradio demo with headless Chrome (screenshots at a fixed rate) and encode an MP4.

usage: python record.py <out.mp4> <intro.png> <outro.png> query1 [query2 ...]
"""
import os, subprocess, sys, time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys

OUT, INTRO, OUTRO, QUERIES = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
FRAMES = Path(__file__).resolve().parent / "cache" / "rec"
FRAMES.mkdir(parents=True, exist_ok=True)
for f in FRAMES.glob("*.png"):
    f.unlink()
FPS = 4
W, H = 1600, 1000

opt = webdriver.ChromeOptions()
opt.add_argument("--headless=new")
opt.add_argument(f"--window-size={W},{H}")
opt.add_argument("--hide-scrollbars")
drv = webdriver.Chrome(options=opt)
drv.get("http://127.0.0.1:7860")
time.sleep(4)
n = 0


def snap(secs):
    global n
    end = time.time() + secs
    while time.time() < end:
        t = time.time()
        drv.save_screenshot(str(FRAMES / f"r{n:05d}.png"))
        n += 1
        time.sleep(max(0, 1 / FPS - (time.time() - t)))


def choose(name):
    box = drv.find_element(By.CSS_SELECTOR, "input[role='listbox'], .wrap input")
    box.click()
    box.send_keys(Keys.CONTROL, "a")
    box.send_keys(name)
    time.sleep(0.6)
    box.send_keys(Keys.ENTER)


snap(2)
for q in QUERIES:
    drv.execute_script("window.scrollTo(0, 0)")
    choose(q)
    snap(1.5)
    drv.find_element(By.XPATH, "//button[contains(., 'Run KPR + QC')]").click()
    # record while the model runs on CPU, until the result text names this query
    t0 = time.time()
    while time.time() - t0 < 120:
        snap(1)
        if q in drv.find_element(By.TAG_NAME, "body").text and "Stage 2:" in drv.find_element(By.TAG_NAME, "body").text:
            break
    snap(4)
    drv.execute_script("window.scrollTo(0, document.body.scrollHeight)")
    snap(5)
drv.quit()

# encode: intro card, recorded frames at FPS, outro card
lst = FRAMES / "list.txt"
with open(lst, "w") as fh:
    fh.write(f"file '{INTRO}'\nduration 4\n")
    for k in range(n):
        fh.write(f"file '{FRAMES / f'r{k:05d}.png'}'\nduration {1 / FPS}\n")
    fh.write(f"file '{OUTRO}'\nduration 5\nfile '{OUTRO}'\n")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:white,fps=25,format=yuv420p",
                "-c:v", "libx264", "-crf", "20", OUT], check=True)
print("wrote", OUT, n, "frames")
