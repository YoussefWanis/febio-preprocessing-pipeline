"""Generate the 10x10x20 mm block STL used by examples/hard_nonlinear_block/spec.yaml."""

from __future__ import annotations

from pathlib import Path

import trimesh


def main() -> None:
    out_stl = Path("data/synthetic/hard_nonlinear_block.stl")
    out_stl.parent.mkdir(parents=True, exist_ok=True)
    box = trimesh.creation.box(extents=[10.0, 10.0, 20.0])
    box.apply_translation([5.0, 5.0, 10.0])  # [0,10] x [0,10] x [0,20] mm
    box.export(str(out_stl))
    print(f"Wrote {out_stl}")


if __name__ == "__main__":
    main()
