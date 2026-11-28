"""Check the other official public archives without starting a full download."""

import json
import re
from html import unescape
from pathlib import Path
from urllib.parse import urlencode

import requests

RUN = Path("runs/realcar_shape_v8")


def main():
    items = json.loads((RUN / "official_archives_ids.json").read_text())
    results = []
    for item in items:
        if item["name"] == "HQ200.zip":
            continue
        url = f"https://drive.usercontent.google.com/download?id={item['id']}&export=download&authuser=0&confirm=t"
        with requests.Session() as session:
            for attempt in range(2):
                response = session.get(
                    url, headers={"Range": "bytes=-65536"}, stream=True, timeout=25
                )
                if response.status_code == 206:
                    tail = response.content
                    (RUN / f"{item['name']}.tail").write_bytes(tail)
                    (RUN / f"{item['name']}.url.txt").write_text(url)
                    results.append(
                        dict(
                            name=item["name"],
                            status=206,
                            range=response.headers.get("Content-Range"),
                            tail_bytes=len(tail),
                        )
                    )
                    response.close()
                    break
                html = next(response.iter_content(32768), b"").decode(
                    "utf-8", "replace"
                )
                response.close()
                title = re.findall(r"<title>(.*?)</title>", html)
                action = re.search(r'<form[^>]+action="([^"]+)"', html)
                fields = dict(
                    re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', html)
                )
                if attempt == 0 and action and fields:
                    url = (
                        unescape(action.group(1))
                        + "?"
                        + urlencode({k: unescape(v) for k, v in fields.items()})
                    )
                else:
                    results.append(
                        dict(
                            name=item["name"], status=response.status_code, title=title
                        )
                    )
                    break
        print(json.dumps(results[-1]), flush=True)
    (RUN / "alternative_archive_checks.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
