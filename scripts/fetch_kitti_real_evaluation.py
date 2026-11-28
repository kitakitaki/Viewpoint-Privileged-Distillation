"""Fetch a fixed evaluation-only KITTI subset from the public official mirror."""

import io
import json
import struct
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

RUN = Path("runs/kitti_real_evaluation")
DATA = Path("data/kitti_real_evaluation")
BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    return LOCAL.session


def get_range(url, start, end):
    response = session().get(
        url, headers={"Range": f"bytes={start}-{end}"}, timeout=30, stream=True
    )
    if response.status_code != 206 or not response.headers.get(
        "Content-Range", ""
    ).startswith(f"bytes {start}-"):
        response.close()
        raise RuntimeError("Public archive did not return the requested byte range")
    body = response.content
    response.close()
    return body


class RemoteZip(io.RawIOBase):
    def __init__(self, name, size):
        self.url = BASE + name
        self.length = size
        self.position = 0
        self.cache = (RUN / (name + ".tail")).read_bytes()
        self.start = size - len(self.cache)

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
        size = min(
            size if size >= 0 else self.length - self.position,
            self.length - self.position,
        )
        if not size:
            return b""
        if not (
            self.start <= self.position
            and self.position + size <= self.start + len(self.cache)
        ):
            self.start = self.position
            end = min(self.length - 1, self.start + max(size, 262144) - 1)
            self.cache = get_range(self.url, self.start, end)
        result = self.cache[
            self.position - self.start : self.position - self.start + size
        ]
        self.position += len(result)
        return result


def main():
    RUN.mkdir(exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    ids = [f"{i:06d}" for i in np.linspace(0, 7480, 80, dtype=int)]
    protocol = dict(
        purpose="independent real-road evaluation only, no KITTI training or model/threshold tuning",
        frame_selection="80 uniformly spaced labeled-training frame IDs over 0..7480; fixed before viewing images",
        frame_ids=ids,
        models="frozen v8 seeds 42,7,123 with base/none/real/extra-road; compare all arms",
        sources="public official S3 archive mirror used by installed torchvision.datasets.Kitti",
        main_metric="vehicle-centered shape error at projected measured laser points",
        secondary=["normalized relative shape error", "depth-order accuracy"],
        mask_policy="same frozen Mask R-CNN, car score>=0.5, mask area>=1000; match labels by IoU>=0.5",
        reference_policy="laser points in labeled 3D car box and predicted visible mask, at least 30 pixels; labels are evaluation references only",
        inference_inputs="RGB,D0,detected mask; no GT angle, depth, box or calibration supplied to the refiner",
    )
    (RUN / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    probes = json.loads((RUN / "download_probe.json").read_text())
    sizes = {r["archive"]: int(r["content_range"].split("/")[-1]) for r in probes}
    tasks = []
    for archive, directory, suffix in (
        ("data_object_image_2.zip", "image_2", ".png"),
        ("data_object_velodyne.zip", "velodyne", ".bin"),
        ("data_object_calib.zip", "calib", ".txt"),
        ("data_object_label_2.zip", "label_2", ".txt"),
    ):
        with zipfile.ZipFile(RemoteZip(archive, sizes[archive])) as source:
            for frame in ids:
                name = f"training/{directory}/{frame}{suffix}"
                info = source.getinfo(name)
                target = DATA / name
                if target.exists() and target.stat().st_size == info.file_size:
                    continue
                tasks.append(
                    dict(
                        archive=archive,
                        name=name,
                        offset=info.header_offset,
                        compressed=info.compress_size,
                        size=info.file_size,
                        method=info.compress_type,
                        crc=info.CRC,
                        archive_size=sizes[archive],
                    )
                )
    print(
        json.dumps(
            dict(
                frames=len(ids),
                missing_members=len(tasks),
                compressed_MB=sum(t["compressed"] for t in tasks) / 1e6,
            )
        ),
        flush=True,
    )

    def download(item):
        start = item["offset"]
        end = min(
            item["archive_size"] - 1,
            start + 30 + len(item["name"].encode()) + 256 + item["compressed"],
        )
        block = get_range(BASE + item["archive"], start, end)
        name_size, extra_size = struct.unpack_from("<HH", block, 26)
        begin = 30 + name_size + extra_size
        compressed = block[begin : begin + item["compressed"]]
        decoded = (
            zlib.decompress(compressed, -15) if item["method"] == 8 else compressed
        )
        assert len(decoded) == item["size"] and zlib.crc32(decoded) == item["crc"]
        target = DATA / item["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(decoded)
        return item["name"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(download, tasks), 1):
            if i % 40 == 0 or i == len(tasks):
                print("KITTI evaluation members", i, len(tasks), flush=True)
    (RUN / "download_complete.json").write_text(
        json.dumps(
            dict(frames=80, frame_ids=ids, crc_verified=True, training_use=False),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
