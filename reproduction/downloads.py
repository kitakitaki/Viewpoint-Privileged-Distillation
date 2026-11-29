"""Extract the frozen raw-data selections from official archives."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import shutil
import struct
import tarfile
import threading
import time
import zlib
import zipfile

from reproduction.workspace import read, write

VKITTI = {
    "rgb": ("vkitti_2.0.3_rgb.tar", "rgb_path"),
    "depth": ("vkitti_2.0.3_depth.tar", "depth_path"),
    "instanceSegmentation": ("vkitti_2.0.3_instanceSegmentation.tar", "mask_path"),
}
VKITTI_BASE = "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/"
KITTI_BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
VKITTI_MD5 = {
    "vkitti_2.0.3_rgb.tar": "1e00a143a397c2c53aa9720a868fe34a",
    "vkitti_2.0.3_depth.tar": "1d34a96f870fc5d33b482df87844f5e4",
}


def download_file(url, path):
    """Resume large raw archives when the server supports byte ranges."""
    import requests
    temporary = path.with_suffix(path.suffix + ".part")
    offset = temporary.stat().st_size if temporary.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=180) as response:
        response.raise_for_status()
        append = bool(offset and response.status_code == 206)
        with temporary.open("ab" if append else "wb") as stream:
            for block in response.iter_content(1024 * 1024):
                stream.write(block)
    temporary.replace(path)


def extract_zip_members(source, mapping, workers=4):
    """Mapping contains only known member names and explicitly chosen output paths."""
    if not str(source).startswith(("https://", "http://")):
        with zipfile.ZipFile(source) as archive:
            for name, destination in mapping.items():
                destination = Path(destination)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as stream, destination.open("wb") as output:
                    shutil.copyfileobj(stream, output)
        return
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    from scripts.fetch_3drealcar_sample import RemoteZip
    with zipfile.ZipFile(RemoteZip(source)) as archive:
        infos = [archive.getinfo(name) for name in mapping]
    local = threading.local()

    def extract(info):
        destination = Path(mapping[info.filename])
        if destination.exists() and destination.stat().st_size == info.file_size:
            return
        start = info.header_offset
        end = start + 30 + len(info.filename.encode("utf-8")) + 65536 + info.compress_size
        if not hasattr(local, "session"):
            local.session = requests.Session()
            retries = Retry(total=5, backoff_factor=.5,
                            status_forcelist=(429, 500, 502, 503, 504))
            local.session.mount("https://", HTTPAdapter(max_retries=retries))
        # A dropped large response can fail while reading its body, after the
        # HTTP adapter's retry scope. Retry that complete member as well.
        for attempt in range(4):
            try:
                with local.session.get(source, headers={"Range": f"bytes={start}-{end}"}, timeout=120) as response:
                    response.raise_for_status()
                    if (response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-")):
                        raise RuntimeError("Server did not honor byte ranges; supply a local archive instead.")
                    content = response.content
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(.5 * 2**attempt)
        name_size, extra_size = struct.unpack_from("<HH", content, 26)
        offset = 30 + name_size + extra_size
        payload = content[offset:offset + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(payload, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"Unsupported ZIP compression: {info.compress_type}")
        if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
            raise ValueError(f"ZIP CRC mismatch: {info.filename}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(extract, infos))


def vkitti(archives):
    archives = Path(archives).resolve()
    archives.mkdir(parents=True, exist_ok=True)
    with Path("data/manifests/frames.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for filename, column in VKITTI.values():
        path = archives / filename
        if not path.exists():
            download_file(VKITTI_BASE + filename, path)
        if filename in VKITTI_MD5:
            digest = hashlib.md5()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != VKITTI_MD5[filename]:
                raise ValueError(f"Official archive MD5 mismatch: {path}")
        wanted = {row[column] for row in rows}
        with tarfile.open(path) as archive:
            for member in archive:
                if member.name in wanted:
                    destination = Path("data/vkitti2_selected") / member.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as stream, destination.open("wb") as output:
                        shutil.copyfileobj(stream, output)
                    wanted.remove(member.name)
        if wanted:
            raise ValueError(f"{filename}: {len(wanted)} selected frames are missing")
        print("EXTRACTED", filename, flush=True)
    filename = "vkitti_2.0.3_textgt.tar.gz"
    source = archives / filename
    if not source.exists():
        download_file(VKITTI_BASE + filename, source)
    destination = Path("data") / filename
    if source.resolve() != destination.resolve():
        shutil.copyfile(source, destination)


def realcar(archive_path):
    selection = read("runs/reproduction/realcar_selection.json")
    mapping = {}
    with zipfile.ZipFile(archive_path) as archive:
        # Ignore an optional enclosing directory in a local HQ200 release.
        names = {"/".join(Path(name).parts[-2:]): name for name in archive.namelist()}
        for row in selection["frames_manifest"]:
            for prefix, suffix in (("frame", ".jpg"), ("frame", ".json"),
                                   ("depth", ".png"), ("conf", ".png")):
                filename = f"{prefix}_{row['frame']}{suffix}"
                member = names[f"{row['car']}/{filename}"]
                destination = Path("data/3drealcar_sample/HQ200") / row["car"] / filename
                mapping[member] = destination
    extract_zip_members(archive_path, mapping)
    selection["download_complete"] = True
    write("runs/reproduction/selection.json", selection)
    print("REALCAR_CAPTURES", len(selection["frames_manifest"]), flush=True)


def kitti(archives=None):
    frames = read("runs/kitti_confirmation_v13/protocol.json")["frame_ids"]
    for kind, suffix in (("image_2", ".png"), ("velodyne", ".bin"),
                         ("calib", ".txt"), ("label_2", ".txt")):
        filename = f"data_object_{kind}.zip"
        source = str(Path(archives).resolve() / filename) if archives else KITTI_BASE + filename
        mapping = {f"training/{kind}/{frame}{suffix}":
                   Path("data/kitti_confirmation_v13/training") / kind / f"{frame}{suffix}"
                   for frame in frames}
        extract_zip_members(source, mapping)
        print("EXTRACTED", filename, len(mapping), flush=True)
