"""Capture real browser screenshots of the running dashboard.

Streamlit renders client-side over a websocket, so curl/pdftotext see nothing useful --
this drives a headless Chromium and waits for the app to settle before capturing.

Usage:  python experiments/make_screenshots.py [--url http://127.0.0.1:8501] [--pages 1,2,10]
"""
import argparse, pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'screenshots'; OUT.mkdir(exist_ok=True)

PAGES=['1 · Executive Dashboard','2 · Live 6G Simulation','3 · Resource Management',
       '4 · Network Orchestration','5 · Network Topology','6 · AI Controller',
       '7 · AI Feedback Loop','8 · Performance Analysis','9 · AI / RL Training',
       '10 · Ablation Study','11 · Robustness & Scalability','12 · Research Results',
       '13 · System Architecture','14 · Presentation Demo','15 · About the Research']

def settle(page,timeout=60000):
    """Wait until Streamlit reports it is no longer running a script."""
    page.wait_for_selector('[data-testid="stSidebar"]',timeout=timeout)
    try:
        page.wait_for_function(
            "() => !document.querySelector('[data-testid=\'stStatusWidget\']')",
            timeout=timeout)
    except Exception:
        pass
    page.wait_for_timeout(2500)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--url',default='http://127.0.0.1:8501')
    ap.add_argument('--pages',default='all')
    ap.add_argument('--width',type=int,default=1600)
    ap.add_argument('--height',type=int,default=1000)
    a=ap.parse_args()
    want=PAGES if a.pages=='all' else [PAGES[int(i)-1] for i in a.pages.split(',')]

    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(args=['--no-sandbox','--disable-dev-shm-usage'])
        pg=b.new_page(viewport={'width':a.width,'height':a.height},device_scale_factor=1)
        pg.goto(a.url,wait_until='domcontentloaded',timeout=90000)
        settle(pg)
        for name in want:
            n=PAGES.index(name)+1
            try:
                # click the sidebar radio entry whose label matches this page
                pg.get_by_text(name,exact=True).first.click(timeout=20000)
                settle(pg)
            except Exception as e:
                print(f'  page {n}: navigation failed ({type(e).__name__})')
            f=OUT/f'page{n:02d}_{name.split("·")[1].strip().lower().replace(" ","_").replace("/","")}.png'
            pg.screenshot(path=str(f),full_page=True)
            print(f'  wrote {f.name}  ({f.stat().st_size//1024} KB)')
        b.close()
    print('screenshots in',OUT)

if __name__=='__main__': main()
