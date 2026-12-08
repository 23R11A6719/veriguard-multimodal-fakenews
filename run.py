import argparse
import sys
import threading
import time
import webbrowser
import uvicorn

from app.config import HOST, PORT

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def open_browser(url: str) -> None:
    time.sleep(1.5)
    print(f"\n[+] Opening VeriGuard AI in your browser: {url}\n")
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VeriGuard AI Multimodal Fake News Detector")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open a web browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 72)
    print("  VERIGUARD AI — MULTIMODAL FAKE NEWS & DEEPFAKE DETECTOR")
    print("=" * 72)
    print(f"  Web UI       : {url}")
    print(f"  API Docs     : {url}/docs")
    print("  Modalities   : Text | Image (OCR + ELA) | Audio (Whisper) | Video")
    print("=" * 72)

    if not args.no_browser:
        threading.Thread(target=open_browser, args=(url,), daemon=True).start()

    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
