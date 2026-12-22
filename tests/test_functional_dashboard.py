"""Functional tests (Playwright + Microsoft Edge): training_report_dashboard.html."""
import os
import pathlib

import pytest

from conftest import REPO

sync_api = pytest.importorskip("playwright.sync_api")
URL = pathlib.Path(os.path.join(REPO, "training_report_dashboard.html")).as_uri()
SHOTS = os.path.join(os.path.dirname(__file__), "..", "reports", "screenshots")


@pytest.fixture(scope="module")
def page():
    os.makedirs(SHOTS, exist_ok=True)
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        pg = browser.new_page(viewport={"width": 1400, "height": 900})
        pg.errors = []
        pg.on("pageerror", lambda e: pg.errors.append(str(e)))
        pg.goto(URL, wait_until="networkidle")
        yield pg
        browser.close()


def test_ft01_page_loads_with_title(page):
    assert "肝臟超音波影像生成模型" in page.locator("h1").inner_text()
    page.screenshot(path=os.path.join(SHOTS, "ft01_top.png"))


def test_ft02_no_javascript_errors(page):
    assert page.errors == []


def test_ft03_all_sections_present(page):
    h2 = page.locator("h2").all_inner_texts()
    for s in ("核心成果指標", "模型架構與訓練配置", "Loss 曲線", "生成影像品質展示", "三代模型迭代歷程", "Checkpoint", "結論"):
        assert any(s in h for h in h2), s


def test_ft04_loss_chart_rendered(page):
    n = page.evaluate("Chart.getChart('lossChart').data.datasets[0].data.length")
    assert n > 100
    assert page.locator("#lossChart").bounding_box()["height"] > 100


def test_ft05_tab_switch_to_average(page):
    page.get_by_role("button", name="每 5000 步平均").click()
    assert page.locator("#tab-avg").get_attribute("class").split().count("active") == 1
    assert "active" not in page.locator("#tab-raw").get_attribute("class").split()
    assert page.evaluate("Chart.getChart('avgChart') !== undefined")
    page.locator("#tab-avg").scroll_into_view_if_needed()
    page.screenshot(path=os.path.join(SHOTS, "ft05_avg_tab.png"))


def test_ft06_tab_switch_back_to_raw(page):
    page.get_by_role("button", name="原始 Loss 曲線").click()
    assert "active" in page.locator("#tab-raw").get_attribute("class").split()
    assert "active" in page.get_by_role("button", name="原始 Loss 曲線").get_attribute("class").split()


def test_ft07_all_images_decode(page):
    broken = page.evaluate("[...document.images].filter(i => !(i.complete && i.naturalWidth > 0)).length")
    total = page.evaluate("document.images.length")
    assert total == 27 and broken == 0


def test_ft08_checkpoint_table_has_240_rows(page):
    rows = page.locator(".ckpt-table-wrap table tr").count() - 1
    assert rows == 240
    assert page.locator(".ckpt-table-wrap tr").nth(1).inner_text().startswith("checkpoint-500")


def test_ft09_mobile_viewport_no_horizontal_overflow(page):
    page.set_viewport_size({"width": 390, "height": 844})
    page.reload(wait_until="networkidle")
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    page.screenshot(path=os.path.join(SHOTS, "ft09_mobile.png"))
    page.set_viewport_size({"width": 1400, "height": 900})
    assert overflow <= 0, f"page is {overflow}px wider than a 390px phone screen"
