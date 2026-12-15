"""Selectively download Bologna femur STL, mesh (.cdb), and Young's modulus CSV via HTTP Range.

Dataset: "Load-to-failure prediction through CT-based subject-specific FE models"
Source:  https://amsacta.unibo.it/id/eprint/9101/ (CC BY 4.0)
Readme:  https://amsacta.unibo.it/9101/2/Readme.md

Because AMSActa.zip is ~3.07 GB (mostly 17 full CT scans), this script uses HTTP
Range requests to read only the ZIP central directory and extract the selected
femur STL, Ansys .cdb mesh (used to compute the authors' element centroids),
and YoungsModulus CSV, then builds a centroid+E CSV for resampling onto our own mesh.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ZIP_URL = "https://amsacta.unibo.it/id/eprint/9101/3/AMSActa.zip"
README_URL = "https://amsacta.unibo.it/9101/2/Readme.md"


class _HTTPRangeFile:
    """Minimal seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, chunk_cache_bytes: int = 4 * 1024 * 1024) -> None:
        self.url = url
        self.pos = 0
        self.chunk_cache_bytes = chunk_cache_bytes
        self._cache_start = -1
        self._cache_data = b""

        # Probe final URL & total size via a 1-byte Range GET
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            m = re.search(r"/(\d+)$", cr)
            if not m:
                raise RuntimeError(f"Server does not support HTTP Range requests (Content-Range={cr!r}).")
            self.size = int(m.group(1))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            self.pos = offset
        elif whence == os.SEEK_CUR:
            self.pos += offset
        elif whence == os.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            want_len = min(self.chunk_cache_bytes, self.size - self.pos)
        else:
            want_len = min(int(size), self.size - self.pos)
        if want_len <= 0:
            return b""

        # Serve from cache if fully contained
        if (
            self._cache_start >= 0
            and self.pos >= self._cache_start
            and self.pos + want_len <= self._cache_start + len(self._cache_data)
        ):
            off = self.pos - self._cache_start
            out = self._cache_data[off : off + want_len]
            self.pos += len(out)
            return out

        fetch_len = max(want_len, self.chunk_cache_bytes)
        fetch_end = min(self.pos + fetch_len - 1, self.size - 1)
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{fetch_end}"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            chunk = resp.read()
        self._cache_start = self.pos
        self._cache_data = chunk
        out = chunk[:want_len]
        self.pos += len(out)
        return out


def parse_ansys_cdb_centroids(cdb_path: Path) -> dict[int, tuple[float, float, float]]:
    """Parse NBLOCK (fixed-width Fortran format) and EBLOCK from an Ansys .cdb file."""
    nodes: dict[int, tuple[float, float, float]] = {}
    centroids: dict[int, tuple[float, float, float]] = {}

    with cdb_path.open("r", encoding="utf-8", errors="replace") as fh:
        lines_iter = iter(fh)
        for raw_line in lines_iter:
            upper = raw_line.strip().upper()

            if upper.startswith("NBLOCK"):
                fmt_line = next(lines_iter, "").strip()
                # Parse Fortran format e.g. (3i9,6e21.13e3) or (3i8,6e20.13)
                m_fmt = re.match(r"\((\d+)i(\d+)\s*,\s*\d+[efg](\d+)", fmt_line, re.IGNORECASE)
                if m_fmt:
                    n_ints = int(m_fmt.group(1))
                    w_int = int(m_fmt.group(2))
                    w_flt = int(m_fmt.group(3))
                    f0 = n_ints * w_int
                else:
                    w_int, w_flt, f0 = 9, 21, 27

                for row in lines_iter:
                    s = row.strip()
                    if not s or s.startswith("-1") or s.upper().startswith("N,R5"):
                        break
                    if len(row) >= f0 + 3 * w_flt:
                        try:
                            nid = int(row[0:w_int])
                            x = float(row[f0 : f0 + w_flt])
                            y = float(row[f0 + w_flt : f0 + 2 * w_flt])
                            z = float(row[f0 + 2 * w_flt : f0 + 3 * w_flt])
                            nodes[nid] = (x, y, z)
                        except ValueError:
                            pass
                continue

            if upper.startswith("EBLOCK"):
                is_solid = "SOLID" in upper
                _fmt_line = next(lines_iter, "").strip()
                for row in lines_iter:
                    s = row.strip()
                    if not s or s.startswith("-1"):
                        break
                    parts = s.split()
                    if is_solid and len(parts) >= 12:
                        try:
                            n_nodes = int(parts[8])
                            eid = int(parts[10])
                            elem_nodes = [int(p) for p in parts[11:]]
                            if n_nodes > len(elem_nodes):
                                cont = next(lines_iter, "").strip()
                                elem_nodes.extend(int(p) for p in cont.split())
                            # SOLID187 tet10: first 4 nodes are the tetrahedral corners
                            corner_ids = elem_nodes[:4]
                            p0 = nodes.get(corner_ids[0])
                            p1 = nodes.get(corner_ids[1])
                            p2 = nodes.get(corner_ids[2])
                            p3 = nodes.get(corner_ids[3])
                            if p0 and p1 and p2 and p3:
                                centroids[eid] = (
                                    0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
                                    0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
                                    0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
                                )
                        except (ValueError, IndexError):
                            pass
                continue

    return centroids


def list_relevant_zip_members(zf: zipfile.ZipFile) -> list[str]:
    keep_prefixes = ("segmentation/", "mesh/", "youngsmodulus/", "bbct-hip")
    out = []
    for info in zf.infolist():
        low = info.filename.lower()
        if any(k in low for k in keep_prefixes) and not info.is_dir():
            out.append(info.filename)
    return sorted(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Bologna femur STL + E-modulus CSV selectively.")
    parser.add_argument("--out", type=str, default="data/bologna_femur", help="Output directory")
    parser.add_argument("--side", choices=["Left", "Right"], default="Left", help="Femur side")
    parser.add_argument("--protocol", type=str, default="P80", help="CT protocol STL/column (default: P80)")
    parser.add_argument("--list-only", action="store_true", help="List relevant files inside remote ZIP and exit")
    parser.add_argument("--local-only", action="store_true", help="Skip remote download and rebuild centroid CSV from local files")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    side_char = "L" if args.side == "Left" else "R"

    if args.local_only:
        extracted = {
            "stl": out_dir / f"{args.protocol}{side_char}.stl",
            "csv": out_dir / f"E_values_{args.side}.csv",
            "cdb": out_dir / f"{args.protocol}{side_char}.cdb",
        }
    else:
        # Save Readme.md for local audit
        readme_out = out_dir / "Readme.md"
        if not readme_out.is_file():
            urllib.request.urlretrieve(README_URL, readme_out)

        rf = _HTTPRangeFile(ZIP_URL)
        print(f"Remote AMSActa.zip size: {rf.size / (1024**3):.2f} GiB (using selective HTTP Range download)")
        with zipfile.ZipFile(rf) as zf:
            members = list_relevant_zip_members(zf)
            if args.list_only:
                for name in members:
                    info = zf.getinfo(name)
                    print(f"  {info.file_size / (1024**2):7.2f} MiB  {name}")
                return

            stl_target = f"{args.protocol}{side_char}.stl".lower()
            csv_target = f"e_values_{args.side}.csv".lower()

            chosen: dict[str, str] = {}
            for name in members:
                low = name.lower()
                base = Path(name).name.lower()
                if base == stl_target:
                    chosen["stl"] = name
                elif base == csv_target:
                    chosen["csv"] = name
                elif base == "bbct-hip.docx":
                    chosen["docx"] = name
                elif base == f"{args.protocol}{side_char}.cdb".lower():
                    chosen["cdb"] = name

            if "cdb" not in chosen:
                cdbs = [m for m in members if m.lower().endswith(".cdb")]
                if len(cdbs) == 1:
                    chosen["cdb"] = cdbs[0]
                else:
                    for c in cdbs:
                        if args.side.lower() in c.lower():
                            chosen["cdb"] = c
                            break

            print("Selected members to download:")
            for k, v in chosen.items():
                sz = zf.getinfo(v).file_size / (1024**2)
                print(f"  [{k}] {v} ({sz:.2f} MiB)")

            extracted = {}
            for k, member in chosen.items():
                dest = out_dir / Path(member).name
                info = zf.getinfo(member)
                if not dest.is_file() or dest.stat().st_size != info.file_size:
                    comp_mb = info.compress_size / (1024**2)
                    uncomp_mb = info.file_size / (1024**2)
                    print(
                        f"Downloading {member} ({comp_mb:.2f} MiB compressed / {uncomp_mb:.2f} MiB raw) -> {dest} ...",
                        flush=True,
                    )
                    start = info.header_offset
                    end = min(rf.size - 1, start + info.compress_size + 4096)
                    req = urllib.request.Request(
                        rf.url, headers={"Range": f"bytes={start}-{end}"}
                    )
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        local_hdr = resp.read(30)
                        if local_hdr[:4] != b"PK\x03\x04":
                            raise RuntimeError(f"Unexpected ZIP local header signature for {member}")
                        fname_len = int.from_bytes(local_hdr[26:28], "little")
                        extra_len = int.from_bytes(local_hdr[28:30], "little")
                        if fname_len + extra_len > 0:
                            resp.read(fname_len + extra_len)

                        import zlib

                        decomp = zlib.decompressobj(-zlib.MAX_WBITS) if info.compress_type == zipfile.ZIP_DEFLATED else None
                        remaining = info.compress_size
                        written = 0
                        tmp_dest = dest.with_suffix(dest.suffix + ".part")
                        with tmp_dest.open("wb") as dst:
                            while remaining > 0:
                                chunk = resp.read(min(1 << 20, remaining))
                                if not chunk:
                                    break
                                remaining -= len(chunk)
                                data_out = decomp.decompress(chunk) if decomp is not None else chunk
                                dst.write(data_out)
                                written += len(data_out)
                            if decomp is not None:
                                tail = decomp.flush()
                                dst.write(tail)
                                written += len(tail)
                        tmp_dest.replace(dest)
                        print(f"  done ({written / (1024**2):.2f} MiB written)", flush=True)
                extracted[k] = dest

    # Inspect downloaded E_values CSV and build centroid-mapped CSV if .cdb is present
    if "csv" in extracted:
        csv_path = extracted["csv"]
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
            sample_rows = [next(reader, []) for _ in range(5)]
        print(f"\nCSV header ({csv_path.name}): {header}")
        for r in sample_rows:
            print(f"  sample row: {r[:8]}")

        if "cdb" in extracted:
            print(f"\nParsing Ansys mesh {extracted['cdb'].name} for element centroids ...")
            centroids = parse_ansys_cdb_centroids(extracted["cdb"])
            print(f"Parsed {len(centroids)} element centroids from {extracted['cdb'].name}")

            # Join element centroids with E values for chosen protocol
            out_field_csv = out_dir / f"femur_{args.side.lower()}_{args.protocol}_E_centroids.csv"
            with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                dict_reader = csv.DictReader(fh)
                fnames = [f.strip() for f in (dict_reader.fieldnames or [])]
                # Find protocol column (e.g. P80 or F_P80)
                proto_col = None
                for fn in fnames:
                    if fn.upper() in (args.protocol.upper(), f"F_{args.protocol.upper()}", "E", "YOUNGS_MODULUS"):
                        proto_col = fn
                        break
                if proto_col is None and len(fnames) >= 2:
                    proto_col = fnames[1]
                id_col = fnames[0] if fnames else None

                vals_collected: list[float] = []
                matched = 0
                with out_field_csv.open("w", encoding="utf-8", newline="") as out_fh:
                    w = csv.writer(out_fh)
                    w.writerow(["elem_id", "x", "y", "z", "E"])
                    for row_idx, row in enumerate(dict_reader, start=1):
                        clean_row = {k.strip(): v for k, v in row.items() if k is not None}
                        # Element ID may be explicit in column 0 or implicit 1..N row order
                        eid = row_idx
                        if id_col and id_col.lower() in (
                            "id",
                            "elem",
                            "elem_id",
                            "element",
                            "element_id",
                            "element number",
                            "",
                        ):
                            try:
                                eid = int(float(clean_row[id_col]))
                            except (ValueError, KeyError):
                                eid = row_idx
                        if eid in centroids and proto_col in clean_row:
                            try:
                                e_val = float(clean_row[proto_col])
                            except ValueError:
                                continue
                            cx, cy, cz = centroids[eid]
                            w.writerow([eid, f"{cx:.6f}", f"{cy:.6f}", f"{cz:.6f}", f"{e_val:.6g}"])
                            vals_collected.append(e_val)
                            matched += 1

            if vals_collected:
                arr = np.asarray(vals_collected)
                print(
                    f"Wrote {matched} rows to {out_field_csv} (column={proto_col!r}): "
                    f"min={arr.min():.4g}, median={np.median(arr):.4g}, max={arr.max():.4g}"
                )


if __name__ == "__main__":
    main()
