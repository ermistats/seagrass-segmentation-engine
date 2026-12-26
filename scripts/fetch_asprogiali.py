"""Asprogiali orthophoto (Zenodo 13866970) and field points (13868872), both iSea, CC BY 4.0.

The orthophoto is 739 MB of uncompressed RGBA rows. It is read in pieces over HTTP, four at a time, and
averaged over 2 x 2 pixels on arrival, so the full file never touches the disk. Finished pieces are kept: run
again after a broken connection and it continues. The result is the 0.25 m image that the benchmark uses.
"""

import http.client
import json
import struct
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from affine import Affine

from posimap.raster import open_mosaic, write_geotiff

OUT = Path("data/external/asprogiali")
FILES = "https://zenodo.org/records/{}/files/{}?download=1"
IMAGE = FILES.format(13866970, "Asprogiali_Orthophotomap.tif")
ROWS = 64  # rows of a piece: 3.8 MB


def get(url, first=None, last=None, tries=12):
    """Bytes of a file or of a part of it. A broken transfer goes on from the byte where it stopped."""
    data, k = b"", 0
    while True:
        h = {"User-Agent": "posimap"}
        if first is not None:
            h["Range"] = f"bytes={first + len(data)}-{last}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                if first is None:
                    return r.read()
                while part := r.read(1 << 16):
                    data, k = data + part, 0
            if len(data) == last - first + 1:
                return data
        except (OSError, http.client.HTTPException):
            pass
        k += 1
        if k > tries:
            raise OSError(f"{url}: no data after {tries} attempts")
        time.sleep(min(2**k, 60))


def layout():
    """Size, georeference and place of the first row, from the TIFF header. Refuses any other layout."""
    head = get(IMAGE, 0, 16383)
    assert head[:4] == b"II*\0", "little-endian TIFF expected"
    at = struct.unpack("<I", head[4:8])[0]
    ifd = get(IMAGE, at, at + 4095) if at + 4096 > len(head) else head[at:]
    tags = {}
    for i in range(struct.unpack("<H", ifd[:2])[0]):
        tag, kind, count, value = struct.unpack("<HHI4s", ifd[2 + 12 * i : 14 + 12 * i])
        code = {3: "H", 4: "I", 12: "d"}.get(kind)
        if code is None:
            continue
        size = struct.calcsize(code) * count
        raw = value[:size] if size <= 4 else get(IMAGE, o := struct.unpack("<I", value)[0], o + size - 1)
        tags[tag] = struct.unpack(f"<{count}{code}", raw)
    w, h = tags[256][0], tags[257][0]
    offsets = np.array(tags[273], np.int64)
    assert tags[259][0] == 1 and tags[277][0] == 4 and tags[278][0] == 1 and tags.get(284, (1,))[0] == 1
    assert (np.diff(offsets) == 4 * w).all(), "rows are not contiguous"
    (sx, sy, _), (_, _, _, x, y, _) = tags[33550], tags[33922]
    return w, h, int(offsets[0]), Affine(sx, 0, x, 0, -sy, y)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("shp", "dbf", "shx", "prj", "cpg"):
        f = OUT / f"points.{ext}"
        if not f.exists():
            f.write_bytes(get(FILES.format(13868872, f"Aquaculture_Groundthruthing.{ext}")))
    f = OUT / "Validation_Points.pdf"
    if not f.exists():
        f.write_bytes(
            get(FILES.format(13868872, urllib.parse.quote("Validation Points at Municipality of Xiromero.pdf")))
        )

    w, h, start, tr = layout()
    w2, h2 = w // 2, h // 2
    half, log = OUT / "half.dat", OUT / "half.json"
    done = set(json.loads(log.read_text())) if log.exists() and half.exists() else set()
    a = np.memmap(half, np.uint8, "r+" if done else "w+", shape=(h2, w2, 4))

    def piece(r):
        n = min(ROWS, 2 * h2 - r)
        q = np.frombuffer(get(IMAGE, start + r * 4 * w, start + (r + n) * 4 * w - 1), np.uint8).reshape(n, w, 4)
        q = q[:, : 2 * w2].reshape(n // 2, 2, w2, 2, 4).astype(np.uint16)
        seen = q[..., 3:] > 127
        k = seen.sum((1, 3))
        a[r // 2 : (r + n) // 2, :, :3] = (q[..., :3] * seen).sum((1, 3)) // np.maximum(k, 1)
        a[r // 2 : (r + n) // 2, :, 3] = 255 * (k[..., 0] >= 2)
        return r

    todo = [r for r in range(0, 2 * h2, ROWS) if r not in done]
    print(f"{w} x {h} pixels, {len(todo)} pieces to fetch", flush=True)
    with ThreadPoolExecutor(4) as pool:
        for i, r in enumerate(pool.map(piece, todo), 1):
            done.add(r)
            a.flush()
            log.write_text(json.dumps(sorted(done)))
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}", flush=True)
    tr2 = tr * Affine.scale(2)
    write_geotiff(OUT / "half.tif", np.moveaxis(np.asarray(a), -1, 0), tr2, "EPSG:4326")
    s = open_mosaic(OUT / "half.tif")
    b = np.concatenate([np.moveaxis(s.rgb, -1, 0), s.valid[None].astype(np.uint8) * 255])
    write_geotiff(OUT / "mosaic_025.tif", b, s.transform, s.crs)
    for f in (half, log, OUT / "half.tif"):
        f.unlink()
    print(s.shape, s.crs, "photographed", round(float(s.valid.mean()), 3))


if __name__ == "__main__":
    main()
