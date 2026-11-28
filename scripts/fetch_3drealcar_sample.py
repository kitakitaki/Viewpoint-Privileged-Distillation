"""Extract selected official HQ200 ZIP members using HTTP byte ranges."""

import argparse
import io
import json
import random
import re
import zipfile
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        response = self.session.get(url, headers={"Range": "bytes=-65536"}, timeout=90)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError("Server did not honor byte ranges")
        self.length = int(response.headers["Content-Range"].split("/")[-1])
        self.position = 0
        self.cache_start = self.length - len(response.content)
        self.cache = response.content

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (
            offset
            if whence == 0
            else self.position + offset if whence == 1 else self.length + offset
        )
        return self.position

    def read(self, size=-1):
        if size < 0:
            size = self.length - self.position
        size = min(size, self.length - self.position)
        if size == 0:
            return b""
        start = self.position
        if not (
            self.cache_start <= start
            and start + size <= self.cache_start + len(self.cache)
        ):
            end = min(self.length - 1, start + max(size, 262144) - 1)
            response = self.session.get(
                self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=90
            )
            response.raise_for_status()
            if response.status_code != 206 or not response.headers[
                "Content-Range"
            ].startswith(f"bytes {start}-"):
                raise RuntimeError("Unexpected range response")
            self.cache_start, self.cache = start, response.content
        result = self.cache[start - self.cache_start : start - self.cache_start + size]
        self.position += len(result)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vehicles", type=int, default=1)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run = Path("runs/two_dataset_v3")
    url = (run / "hq200_url.txt").read_text().strip()
    with zipfile.ZipFile(RemoteZip(url)) as archive:
        infos = archive.infolist()
        (run / "hq200_members.json").write_text(
            json.dumps(
                [
                    dict(
                        name=x.filename,
                        size=x.file_size,
                        compressed=x.compress_size,
                        offset=x.header_offset,
                        method=x.compress_type,
                        crc=x.CRC,
                    )
                    for x in infos
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        groups = {}
        for info in infos:
            match = re.search(r"(?:^|/)(202\d[^/]+)/", info.filename)
            if match:
                groups.setdefault(match[1], []).append(info)
        names = sorted(groups)
        random.Random(42).shuffle(names)
        print(
            json.dumps(
                {
                    "members": len(infos),
                    "vehicles": len(groups),
                    "examples": [x.filename for x in infos[:25]],
                }
            ),
            flush=True,
        )
        if args.metadata_only:
            return
        selected = []
        for car in names[: args.vehicles]:
            items = groups[car]
            rgb = sorted(
                [x for x in items if re.search(r"/frame_\d+\.jpg$", x.filename)],
                key=lambda x: x.filename,
            )
            indices = [
                round(i * (len(rgb) - 1) / max(1, args.views - 1))
                for i in range(min(args.views, len(rgb)))
            ]
            stems = [Path(rgb[i].filename).stem.split("_")[-1] for i in indices]
            for info in items:
                base = Path(info.filename).name
                if base in ("info.json", "annotations.json") or any(
                    base == prefix + stem + ext
                    for stem in stems
                    for prefix, ext in (
                        ("frame_", ".jpg"),
                        ("frame_", ".json"),
                        ("depth_", ".png"),
                        ("conf_", ".png"),
                    )
                ):
                    selected.append(info)

        def download(item):
            index, info = item
            target = Path("data/3drealcar_sample") / info.filename
            if target.exists() and target.stat().st_size == info.file_size:
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            # Local ZIP headers contain variable-length filenames and extra data.
            start = info.header_offset
            end = (
                start
                + 30
                + len(info.filename.encode("utf-8"))
                + 65536
                + info.compress_size
            )
            response = requests.get(
                url, headers={"Range": f"bytes={start}-{end}"}, timeout=90
            )
            response.raise_for_status()
            if response.status_code != 206 or not response.headers[
                "Content-Range"
            ].startswith(f"bytes {start}-"):
                raise RuntimeError("Unexpected range response")
            content = response.content
            name_size, extra_size = struct.unpack_from("<HH", content, 26)
            offset = 30 + name_size + extra_size
            compressed = content[offset : offset + info.compress_size]
            decoded = (
                zlib.decompress(compressed, -15)
                if info.compress_type == 8
                else compressed
            )
            if len(decoded) != info.file_size or zlib.crc32(decoded) != info.CRC:
                raise RuntimeError(f"ZIP integrity check failed: {info.filename}")
            target.write_bytes(decoded)
            print(
                f"{index+1}/{len(selected)} {info.filename} {info.file_size}",
                flush=True,
            )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(download, enumerate(selected)))
        (run / "sample_selection.json").write_text(
            json.dumps(
                {
                    "seed": 42,
                    "vehicles": names[: args.vehicles],
                    "views_per_vehicle": args.views,
                    "source": "official HQ200.zip",
                    "files": [x.filename for x in selected],
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
