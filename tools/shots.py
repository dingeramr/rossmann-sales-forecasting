import asyncio, sys
from playwright.async_api import async_playwright
OUT = "/home/claude/proj/figures/"
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1.5)
        await pg.goto("http://localhost:8501", wait_until="networkidle")
        await pg.wait_for_selector("text=Forecast sales", timeout=120000)
        await pg.wait_for_timeout(4000)
        await pg.screenshot(path=OUT + "app_1_forecast.png", full_page=False)
        tabs = ["Batch forecast (CSV)", "Model comparison", "Update model with new data", "Data insights"]
        names = ["app_2_batch", "app_3_comparison", "app_4_update", "app_5_insights"]
        for t, n in zip(tabs, names):
            await pg.get_by_role("tab", name=t, exact=False).click()
            await pg.wait_for_timeout(3500)
            if n == "app_4_update":
                await pg.get_by_text("Use the sample file", exact=False).click()
                await pg.wait_for_timeout(2500)
                await pg.get_by_role("button", name="Run the update").click()
                await pg.wait_for_selector("text=RMSPE before update", timeout=60000)
                await pg.wait_for_timeout(1500)
                el = pg.get_by_text("RMSPE before update")
                await el.scroll_into_view_if_needed()
            await pg.screenshot(path=OUT + n + ".png", full_page=False)
        await b.close()
asyncio.run(main())
