"""Fetch a small, deterministic bank of REAL natural photographs (Imagenette-160, ImageNet subset).

These photos are used ONLY as the static scene behind the pendulum in the `pendulum_realcam*`
cross-modality tasks (they stand in for the room/table a real camera would look at).
Nothing here is used for supervision of any kind.

Usage:  python scripts/08_fetch_real_backgrounds.py [--n 20] [--out data/real_backgrounds]
"""

from __future__ import annotations

import argparse
import random
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", type=str, default=str(ROOT / "data/real_backgrounds"))
    ap.add_argument("--tgz", type=str, default=str(ROOT / "data/imagenette2-160.tgz"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if len(list(out.glob("bg_*.jpg"))) >= args.n:
        print(f"[bg] {out} already holds >= {args.n} photos; nothing to do.")
        return

    tgz = Path(args.tgz)
    tgz.parent.mkdir(parents=True, exist_ok=True)
    if not tgz.exists():
        print(f"[bg] downloading {URL} -> {tgz}")
        urllib.request.urlretrieve(URL, tgz)

    with tarfile.open(tgz, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and "/val/" in m.name and m.name.lower().endswith(".jpeg")]
        members.sort(key=lambda m: m.name)
        rng = random.Random(12345)
        rng.shuffle(members)
        # one class-balanced pass: at most ceil(n/10) photos per class folder
        per_class: dict[str, int] = {}
        chosen = []
        cap = max(1, -(-args.n // 10))
        for m in members:
            cls = m.name.split("/")[-2]
            if per_class.get(cls, 0) >= cap:
                continue
            per_class[cls] = per_class.get(cls, 0) + 1
            chosen.append(m)
            if len(chosen) == args.n:
                break
        for i, m in enumerate(chosen):
            data = tf.extractfile(m).read()  # type: ignore[union-attr]
            (out / f"bg_{i:02d}.jpg").write_bytes(data)
    print(f"[bg] wrote {len(chosen)} real photos to {out}")


if __name__ == "__main__":
    main()
