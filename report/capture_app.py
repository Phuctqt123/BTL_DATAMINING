"""Chụp lại ảnh giao diện cho Chương 6. Cần app đang chạy ở cổng 8501.

Chạy từ thư mục gốc repo: python report/capture_app.py
"""
import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "graphics"
W = 1360


def shot(page, name, height):
    png = page.screenshot(clip={"x": 40, "y": 30, "width": W - 80, "height": height})
    im = Image.open(io.BytesIO(png)).convert("RGB")
    im.save(OUT / name, quality=92)
    print(name, im.size)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": W, "height": 1500}, device_scale_factor=1.5)
    page.goto("http://localhost:8501")
    page.wait_for_selector('[role="tab"]', timeout=90000)
    time.sleep(8)
    shot(page, "c6_app_overview.jpg", 1185)

    page.get_by_role("tab", name="Marketing").click()
    time.sleep(2)
    page.get_by_role("combobox").first.click()
    time.sleep(1)
    page.get_by_role("option", name="Cần níu kéo").click()
    time.sleep(4)
    shot(page, "c6_app_strategy.jpg", 1295)
    browser.close()
