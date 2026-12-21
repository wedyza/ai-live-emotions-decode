"""Получить RAVDESS Video_Speech (Zenodo 10.5281/zenodo.1188976) с проверкой контрольных сумм.

Архивы берутся из --from-dir (уже скачанные вручную) или качаются с Zenodo. Каждый архив сверяется
с официальным MD5 Zenodo (закреплён ниже) и CRC zip; его SHA-256 закрепляется в reports/ravdess/sources.json
(первый прогон записывает, следующие — сверяют).

Распаковываются только ролики modality=02 (video-only): modality=01 — те же кадры со звуком,
брать оба = точные дубликаты. Результат: $EMO_RAVDESS_DIR (по умолчанию datasets/RAVDESS)/Actor_XX/02-01-*.mp4.

  uv run --no-sync python tools/fetch_ravdess.py --from-dir ~/Downloads            # все найденные актёры
  uv run --no-sync python tools/fetch_ravdess.py --actors 15 16 --download          # докачать с Zenodo
Лицензия RAVDESS: CC BY-NC-SA 4.0 (только некоммерческое использование, атрибуция Livingstone & Russo, 2018).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("EMO_RAVDESS_DIR", ROOT / "datasets/RAVDESS")).resolve()
SOURCES = ROOT / "reports/ravdess/sources.json"
URL = "https://zenodo.org/records/1188976/files/Video_Speech_Actor_{actor}.zip?download=1"
# Официальные MD5 с Zenodo API (records/1188976).
ZENODO_MD5 = {
    "01": "3c8ececaf392b4a9b11b32271f4f6d01", "02": "a6f40d413b2e6ef25b3a595099e59abb",
    "03": "68fa240ddd8a3cc410c64efe5fb2b0e4", "04": "013eed832af1f7e97082aae398a00dbe",
    "05": "b00e17d61374ef6ba86fef35d50a20fb", "06": "3c42877921cc08cfb5c841a0f2cb94a7",
    "07": "bdd29bfe082f80361ec6b589845c283d", "08": "bed5f43d9c18e177e34d4bc1ed9b6d77",
    "09": "775da349c50bf915a1bbcb37379bd092", "10": "70199d1c6902f76e17df308d5c41fa01",
    "11": "824504aa41a8fd575e5459d5701dd378", "12": "2a1f0ddc0ca207beedee6ce2ea863ad7",
    "13": "c5f2fd4fd77941636947620368c612b5", "14": "466d31f4cce92a14b1f4ee884bbdf7d7",
    "15": "4b3b9bc8473e86f884630f2506684887", "16": "a63c54570ebbe6bd616d0dced5630f7e",
    "17": "8b7ae3e5a85d2874ac8e1195e722e047", "18": "fef2131ac361da182c0cb85f3d8e8a6c",
    "19": "abb97d97d8c4e88c866cee1cea9d06d6", "20": "5ddfb22770093bafebdefe8faa449f48",
    "21": "d810cf2ff6863ef91306fc7a16d74fbb", "22": "fee55f72c9871401f23d4b167de3217d",
    "23": "b31e8c8904e66102e7a951694db752d6", "24": "eef90e806c9179bc5b4b098d03647ae3",
}


def digests(path: Path) -> tuple[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def download(actor: str, target: Path) -> None:
    tmp = target.with_suffix(".zip.part")
    with urllib.request.urlopen(URL.format(actor=actor), timeout=60) as r, tmp.open("wb") as out:
        while chunk := r.read(1 << 20):
            out.write(chunk)
    tmp.replace(target)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-dir", type=Path, default=OUT / "_zips", help="где лежат Video_Speech_Actor_XX.zip")
    p.add_argument("--actors", nargs="*", default=None, help="по умолчанию — все архивы, найденные в --from-dir")
    p.add_argument("--download", action="store_true", help="качать с Zenodo отсутствующие архивы в --from-dir")
    args = p.parse_args()

    actors = args.actors or sorted(a for a in ZENODO_MD5 if (args.from_dir / f"Video_Speech_Actor_{a}.zip").exists())
    assert actors, f"нет архивов в {args.from_dir}"
    pinned = json.loads(SOURCES.read_text(encoding="utf-8")) if SOURCES.exists() else {
        "dataset": "RAVDESS Video_Speech", "doi": "10.5281/zenodo.1188976", "license": "CC BY-NC-SA 4.0",
        "extracted": "только modality=02 (video-only)", "zips": {}}
    for actor in actors:
        z = args.from_dir / f"Video_Speech_Actor_{actor}.zip"
        if not z.exists():
            assert args.download, f"{z} нет; добавьте --download"
            args.from_dir.mkdir(parents=True, exist_ok=True)
            download(actor, z)
        md5, sha = digests(z)
        if md5 != ZENODO_MD5[actor]:
            raise ValueError(f"{z.name}: MD5 {md5} != Zenodo {ZENODO_MD5[actor]}")
        known = pinned["zips"].get(z.name)
        if known and known["sha256"] != sha:
            raise ValueError(f"{z.name}: SHA-256 не совпадает с {SOURCES.relative_to(ROOT)}")
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if Path(n).name.startswith("02-") and n.endswith(".mp4")]
            assert len(names) == 60 and all(Path(n).stem.split("-")[6] == actor for n in names), z.name
            if (bad := zf.testzip()) is not None:
                raise ValueError(f"{z.name}: битый CRC у {bad}")
            dst = OUT / f"Actor_{actor}"
            dst.mkdir(parents=True, exist_ok=True)
            for n in names:
                (dst / Path(n).name).write_bytes(zf.read(n))
        pinned["zips"][z.name] = {"md5": md5, "sha256": sha, "size": z.stat().st_size, "video_only_files": len(names)}
        print(f"Actor_{actor}: OK, {len(names)} роликов -> {dst}")
    pinned["zips"] = dict(sorted(pinned["zips"].items()))
    SOURCES.parent.mkdir(parents=True, exist_ok=True)
    SOURCES.write_text(json.dumps(pinned, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
