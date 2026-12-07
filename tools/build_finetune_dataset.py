"""Собрать датасет для дообучения классификатора эмоций из datasets/{devemo,actors,train,test}.

Кропы готовятся ровно тем же путём, что и в сервисе:
видео -> backend.video.extract_frames (10 к/с, <=480 px, JPEG 85) -> YuNet cv-service ->
common.face_preprocessing.prepare_face (режим модели, по умолчанию yunet5_similarity_v1) -> PNG.

Сплиты фиксируются ДО обучения и не пересекаются по людям:
  devemo  — по participant (стратифицированно по меткам, seed);
  actors  — RAVDESS, 3 актёра: по актёру (02 train, 05 val, 19 test);
  fer2013 — Training -> train, PublicTest -> val, PrivateTest -> fer_private_seen
            (уже использован как test в прошлых протоколах, независимым не считается).
Роли: train / val (выбор чекпоинта) / calib (температура и пороги) / test (один раз после заморозки).

Запуск:
  uv run --no-sync python tools/build_finetune_dataset.py [--sources devemo actors fer] [--limit N]
Результат (не в git): datasets/finetune_v1/{manifest.csv, classes.json, crops/...}
Отчёт (в git):       reports/finetune_v1/{protocol.json, data_report.json}
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for src in ["libs/common/src", "backend/src", "cv-service/src"]:
    sys.path.insert(0, str(ROOT / src))
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2 as cv  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from backend.video import extract_frames  # noqa: E402
from common.face_preprocessing import ALIGNED, BBOX, prepare_face  # noqa: E402
from cv_service.detector import _detect  # noqa: E402  (та же детекция и пороги, что в сервисе)
from model.yunet import YuNet  # noqa: E402

log = logging.getLogger("build_finetune")

CLASSES = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
DATASET_VERSION = "finetune_v1"
SEED = 2026120701

# Метки источников -> классы HSEmotion-8. None = не входит в классы модели, исключается (с учётом в отчёте).
DEVEMO_MAP = {"Neutral": "neutral", "Happiness": "happiness", "Surprise": "surprise",
              "Disgust": "disgust", "Anger": "anger", "Confusion": None}
# RAVDESS calm != neutral: отдельная категория датасета, в классы не сводим.
RAVDESS_MAP = {"angry": "anger", "disgust": "disgust", "fearful": "fear", "happy": "happiness",
               "sad": "sadness", "surprised": "surprise", "calm": None}
RAVDESS_ACTOR_SPLIT = {"02": "train", "05": "val", "19": "test"}
FER_MAP = {"angry": "anger", "disgust": "disgust", "fear": "fear", "happy": "happiness",
           "neutral": "neutral", "sad": "sadness", "surprise": "surprise"}
FER_USAGE_SPLIT = {"Training": "train", "PublicTest": "val", "PrivateTest": "fer_private_seen"}
DEVEMO_FRACTIONS = {"train": 0.60, "val": 0.15, "calib": 0.10, "test": 0.15}

# Видео: метка относится ко всему ролику, а выражение обычно не в первых/последних кадрах.
CORE_WINDOW = (0.2, 0.85)
FRAMES_PER_CLIP = 8
FER_UPSCALE = 256  # как в протоколе reliability: 48x48 -> 256, JPEG 95, затем YuNet


@dataclass
class Row:
    source: str
    subject: str
    clip_id: str
    split: str
    label: str | None
    source_label: str
    source_file: str
    frame_index: int
    timestamp_ms: int
    crop_path: str = ""
    crop_mode: str = ""
    crop_sha256: str = ""
    det_score: float | None = None
    face_px: int = 0
    n_faces: int = 0
    status: str = "ok"
    agreement: float | None = None
    intensity: str = ""
    conditions: str = ""
    extra: dict[str, str] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def largest_face(faces):
    return max(faces, key=lambda f: f.bbox.width * f.bbox.height)


class Cropper:
    def __init__(self, mode: str, out_dir: Path) -> None:
        self.mode = mode
        self.out_dir = out_dir
        self.model = YuNet(str(ROOT / "cv-service/src/model/weights/face_detection_yunet_2023mar.onnx"))

    def crop(self, jpeg: bytes, row: Row, rel: str) -> Row:
        image = cv.imdecode(np.frombuffer(jpeg, np.uint8), cv.IMREAD_COLOR)
        if image is None:
            row.status = "decode_error"
            return row
        faces = _detect(image, self.model)
        row.n_faces = len(faces)
        if not faces:
            row.status = "no_face"
            return row
        face = largest_face(faces)
        row.det_score = face.det_score
        row.face_px = min(face.bbox.width, face.bbox.height)
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        points = face.landmarks.points if face.landmarks is not None else None
        b = face.bbox
        try:
            crop = prepare_face(rgb, (b.x, b.y, b.width, b.height), points, self.mode)
        except ValueError as exc:
            row.status = f"bad_geometry: {exc}"
            return row
        ok, png = cv.imencode(".png", cv.cvtColor(crop, cv.COLOR_RGB2BGR))
        assert ok
        data = png.tobytes()
        path = self.out_dir / "crops" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        row.crop_path = path.relative_to(self.out_dir).as_posix()
        row.crop_mode = self.mode
        row.crop_sha256 = hashlib.sha256(crop.tobytes()).hexdigest()
        return row


def sample_video(path: Path) -> list[tuple[int, int, bytes]]:
    frames = list(extract_frames(path, target_fps=10.0, max_height=480, jpeg_quality=85))
    if not frames:
        return []
    lo, hi = (int(len(frames) * q) for q in CORE_WINDOW)
    core = frames[lo:max(hi, lo + 1)]
    idx = np.unique(np.linspace(0, len(core) - 1, min(FRAMES_PER_CLIP, len(core))).round().astype(int))
    return [(core[i].index, core[i].timestamp_ms, core[i].jpeg) for i in idx]


def split_subjects(subject_labels: dict[str, Counter], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Жадная стратификация по людям: человек целиком уходит в один сплит."""
    rng = np.random.default_rng(seed)
    subjects = list(subject_labels)
    rng.shuffle(subjects)
    # Сначала люди с редкими метками, чтобы они разошлись по сплитам.
    totals = sum(subject_labels.values(), Counter())
    rarity = {s: min((totals[l] for l in c), default=1e9) for s, c in subject_labels.items()}
    subjects.sort(key=lambda s: (rarity[s], -sum(subject_labels[s].values())))
    target = {k: Counter({l: n * f for l, n in totals.items()}) for k, f in fractions.items()}
    have = {k: Counter() for k in fractions}
    out = {}
    for s in subjects:
        c = subject_labels[s]
        def deficit(k: str) -> float:
            return sum(max(target[k][l] - have[k][l], 0) * n for l, n in c.items()) / max(sum(target[k].values()), 1)
        best = max(fractions, key=deficit)
        out[s] = best
        have[best] += c
    return out


def iter_devemo(limit: int | None) -> Iterator[tuple[Path, Row]]:
    base = ROOT / "datasets/devemo"
    meta = json.loads((base / "devemo+.json").read_text(encoding="utf-8"))[:limit]
    # Файл, описанный несколько раз (разные participant), нельзя надёжно отнести к человеку -> исключаем.
    # Ролики без записи в JSON не берём вовсе. Оба случая видны в data_report.json.
    per_file = Counter(m["filename"] for m in meta)
    ambiguous = {f for f, n in per_file.items() if n > 1}
    if limit is None:
        for f in sorted({p.name for p in base.glob("*.mp4")} - set(per_file)):
            yield base / f, Row(source="devemo", subject="devemo:?", clip_id=Path(f).stem, split="excluded",
                                label=None, source_label="", source_file=f"devemo/{f}", frame_index=-1,
                                timestamp_ms=-1, status="annotation_missing")
    by_subject: dict[str, Counter] = defaultdict(Counter)
    for m in meta:
        if m["filename"] not in ambiguous:
            by_subject[m["participant"]][m["label"]] += 1
    split = split_subjects(by_subject, DEVEMO_FRACTIONS, SEED)
    for m in meta:
        if m["filename"] in ambiguous:
            yield base / m["filename"], Row(
                source="devemo", subject=f"devemo:{m['participant']}", clip_id=Path(m["filename"]).stem,
                split="excluded", label=None, source_label=m["label"], source_file=f"devemo/{m['filename']}",
                frame_index=-1, timestamp_ms=-1, status="annotation_duplicate_filename")
            continue
        yield base / m["filename"], Row(
            source="devemo", subject=f"devemo:{m['participant']}", clip_id=Path(m["filename"]).stem,
            split=split.get(m["participant"], "excluded"), label=DEVEMO_MAP[m["label"]], source_label=m["label"],
            source_file=f"devemo/{m['filename']}", frame_index=-1, timestamp_ms=-1,
            agreement=m.get("agreement_ratio"), conditions="|".join(m.get("conditions", [])),
            extra={"gender": m.get("gender", "")})


def iter_ravdess(limit: int | None) -> Iterator[tuple[Path, Row]]:
    base = ROOT / "datasets/actors"
    files = sorted(base.glob("*/*.mp4"))[:limit]
    for p in files:
        # 02-01-EE-II-SS-RR-AA: modality, channel, emotion, intensity, statement, repetition, actor
        parts = p.stem.split("-")
        actor = parts[6]
        yield p, Row(
            source="ravdess", subject=f"ravdess:{actor}", clip_id=p.stem, split=RAVDESS_ACTOR_SPLIT[actor],
            label=RAVDESS_MAP[p.parent.name], source_label=p.parent.name,
            source_file=p.relative_to(ROOT / "datasets").as_posix(), frame_index=-1, timestamp_ms=-1,
            intensity={"01": "normal", "02": "strong"}[parts[3]])


def build_videos(items: Iterator[tuple[Path, Row]], cropper: Cropper, rows: list[Row], hashes: dict[str, str]) -> None:
    for path, base in items:
        hashes[base.source_file] = sha256_file(path)
        if base.status != "ok":
            rows.append(base)
            continue
        if base.label is None:
            rows.append(Row(**{**asdict(base), "status": "label_not_in_classes"}))
            continue
        try:
            sampled = sample_video(path)
        except Exception as exc:  # битое видео не должно ронять всю сборку
            rows.append(Row(**{**asdict(base), "status": f"video_error: {exc}"}))
            continue
        for frame_index, ts, jpeg in sampled:
            r = Row(**{**asdict(base), "frame_index": frame_index, "timestamp_ms": ts})
            rows.append(cropper.crop(jpeg, r, f"{base.source}/{base.clip_id}/{frame_index:06d}_f0.png"))
        log.info("%s: %s", base.source, base.clip_id)


def build_fer(cropper: Cropper, rows: list[Row], limit: int | None) -> None:
    files = sorted((ROOT / "datasets").glob("t*/*/*.jpg"))
    files = [p for p in files if p.parts[-3] in ("train", "test")]
    if limit:
        files = files[::max(len(files) // limit, 1)][:limit]
    for i, p in enumerate(files):
        usage = p.stem.split("_")[0]
        with Image.open(p) as im:
            gray = np.asarray(im.convert("L"))
        pix_hash = hashlib.sha256(gray.tobytes()).hexdigest()
        up = Image.fromarray(gray).convert("RGB").resize((FER_UPSCALE, FER_UPSCALE), Image.BICUBIC)
        buf = io.BytesIO()
        up.save(buf, "JPEG", quality=95)
        r = Row(source="fer2013", subject=f"fer2013:{p.stem}", clip_id=p.stem, split=FER_USAGE_SPLIT[usage],
                label=FER_MAP[p.parent.name], source_label=p.parent.name,
                source_file=p.relative_to(ROOT / "datasets").as_posix(), frame_index=0, timestamp_ms=0,
                extra={"pixel_sha256": pix_hash})
        rows.append(cropper.crop(buf.getvalue(), r, f"fer2013/{p.parent.name}/{p.stem}_f0.png"))
        if i % 2000 == 0:
            log.info("fer2013: %d/%d", i, len(files))


def dedupe_fer(rows: list[Row]) -> None:
    """Точные дубликаты пикселей: конфликтующие метки -> исключить; train-копии val/test -> исключить."""
    fer = [r for r in rows if r.source == "fer2013"]
    labels: dict[str, set[str]] = defaultdict(set)
    non_train: set[str] = set()
    in_val: set[str] = set()
    for r in fer:
        h = r.extra["pixel_sha256"]
        labels[h].add(r.label or "")
        if r.split != "train":
            non_train.add(h)
        if r.split == "val":
            in_val.add(h)
    seen: set[tuple[str, str]] = set()
    for r in fer:
        h = r.extra["pixel_sha256"]
        if len(labels[h]) > 1:
            r.status = "dup_conflicting_label"
        elif r.split == "train" and h in non_train:
            r.status = "dup_of_eval_split"
        elif r.split == "fer_private_seen" and h in in_val:
            r.status = "dup_of_val"
        elif (h, r.split) in seen:
            r.status = "dup_within_split"
        seen.add((h, r.split))


def assert_no_leakage(rows: list[Row]) -> dict[str, int]:
    ok = [r for r in rows if r.status == "ok"]
    subj_splits: dict[str, set[str]] = defaultdict(set)
    hash_rows: dict[str, list[Row]] = defaultdict(list)
    for r in ok:
        subj_splits[r.subject].add(r.split)
        hash_rows[r.crop_sha256].append(r)
    bad_subj = {s: v for s, v in subj_splits.items() if len(v) > 1}
    assert not bad_subj, f"subject in several splits: {list(bad_subj.items())[:5]}"
    bad_hash = [[(r.split, r.source_file) for r in rs] for rs in hash_rows.values() if len({r.split for r in rs}) > 1]
    assert not bad_hash, f"{len(bad_hash)} identical crops in several splits, e.g. {bad_hash[:5]}"
    return {"subjects_checked": len(subj_splits), "crops_checked": len(hash_rows)}


def write_outputs(rows: list[Row], out_dir: Path, report_dir: Path, args, hashes: dict[str, str], leak: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    fields = [k for k in asdict(rows[0]) if k != "extra"] + ["extra"]
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            d = asdict(r)
            d["extra"] = json.dumps(d["extra"], ensure_ascii=False)
            w.writerow(d)
    (out_dir / "classes.json").write_text(json.dumps(CLASSES, indent=2))
    manifest_sha = sha256_file(out_dir / "manifest.csv")

    ok = [r for r in rows if r.status == "ok"]
    def table(rs, key):
        t: dict[str, Counter] = defaultdict(Counter)
        for r in rs:
            t[f"{r.source}/{r.split}"][key(r)] += 1
        return {k: dict(sorted(v.items())) for k, v in sorted(t.items())}
    report = {
        "dataset_version": DATASET_VERSION,
        "manifest_sha256": manifest_sha,
        "crop_mode": args.crop_mode,
        "crops_ok_by_source_split_label": table(ok, lambda r: r.label),
        "clips_ok_by_source_split_label": {k: v for k, v in table(
            list({(r.source, r.clip_id): r for r in ok}.values()), lambda r: r.label).items()},
        "subjects_by_source_split": {k: len(v) for k, v in sorted(
            {f"{s}/{sp}": {r.subject for r in ok if r.source == s and r.split == sp}
             for s in {r.source for r in ok} for sp in {r.split for r in ok}}.items()) if v},
        "status_counts": dict(Counter(r.status.split(":")[0] for r in rows)),
        "excluded_labels": dict(Counter(f"{r.source}:{r.source_label}" for r in rows if r.status == "label_not_in_classes")),
        "leakage_check": leak,
        "det_score_quantiles": np.quantile([r.det_score for r in ok], [0.05, 0.5, 0.95]).round(3).tolist() if ok else [],
        "face_px_quantiles": np.quantile([r.face_px for r in ok], [0.05, 0.5, 0.95]).round(1).tolist() if ok else [],
    }
    (report_dir / "data_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    protocol = {
        "dataset_version": DATASET_VERSION,
        "purpose": "Дообучение классификатора видимой мимики под домен камеры (видео) с сохранением FER2013 как дополнительного train.",
        "baseline_to_compare": "models/emotion_reliable (default) и models/emotion_consensus (variant1)",
        "classes": CLASSES,
        "label_mapping": {"devemo": DEVEMO_MAP, "ravdess": RAVDESS_MAP, "fer2013": FER_MAP},
        "preprocessing": {
            "video": "backend.video.extract_frames(target_fps=10, max_height=480, jpeg_quality=85)",
            "video_frames": f"{FRAMES_PER_CLIP} равномерно в окне {CORE_WINDOW} длительности ролика",
            "fer2013": f"48x48 L -> RGB -> bicubic {FER_UPSCALE} -> JPEG 95",
            "detector": "YuNet cv-service, score>=0.6, при нескольких лицах берётся самое крупное",
            "crop": f"common.face_preprocessing.prepare_face(mode={args.crop_mode!r}) -> PNG",
        },
        "splits": {
            "devemo": {"by": "participant", "fractions": DEVEMO_FRACTIONS, "seed": SEED, "method": "greedy label-stratified"},
            "ravdess": {"by": "actor", "assignment": RAVDESS_ACTOR_SPLIT},
            "fer2013": {"by": "official usage", "assignment": FER_USAGE_SPLIT,
                        "dedup": "exact pixel SHA-256: конфликтующие метки, train-копии val/test и PrivateTest-копии PublicTest исключены"},
        },
        "roles": {
            "train": "обучение",
            "val": "выбор гиперпараметров и чекпоинта",
            "calib": "температура (NLL) и пороги отказа; только devemo",
            "test": "один прогон после заморозки весов+policy; devemo test + ravdess actor 19",
            "fer_private_seen": "не независим (использован в RELIABILITY_REPORT); только для сравнения с прошлыми отчётами",
        },
        "release_gate_proposal": {
            "primary": "devemo test: macro-F1 raw и precision среди ответов при coverage — оба не хуже emotion_reliable",
            "secondary": "fer_private_seen: деградация macro-F1 не более 2 п.п. относительно emotion_reliable",
            "note": "Порог утвердить командой ДО первого просмотра test.",
        },
        "limitations": [
            "RAVDESS: всего 3 актёра; test по ravdess = 1 человек, метрика очень шумная.",
            "DevEmo: мало anger (5 роликов) и disgust (9); fear, sadness, contempt отсутствуют.",
            "Метка ролика переносится на все выбранные кадры; часть кадров может не содержать выражения.",
            "FER2013 train уже использован при обучении emotion_reliable — пересечение по данным с baseline.",
            "Confusion (DevEmo) и calm (RAVDESS) не входят в классы модели и исключены.",
            "DevEmo: devemo+_165.mp4 описан в JSON дважды (P8 и P48), у devemo+_166.mp4 записи нет — оба исключены до ручной проверки.",
        ],
        "source_files_sha256": dict(sorted(hashes.items())),
        "manifest_sha256": manifest_sha,
        "args": {"sources": args.sources, "limit": args.limit},
    }
    (report_dir / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ("crops_ok_by_source_split_label", "status_counts", "leakage_check")},
                     indent=1, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", choices=["devemo", "actors", "fer"], default=["devemo", "actors", "fer"])
    p.add_argument("--crop-mode", choices=[ALIGNED, BBOX], default=ALIGNED)
    p.add_argument("--limit", type=int, default=None, help="для быстрой проверки: столько файлов из каждого источника")
    p.add_argument("--out", type=Path, default=ROOT / "datasets" / DATASET_VERSION)
    p.add_argument("--report", type=Path, default=ROOT / "reports" / DATASET_VERSION)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("cv_service", "common"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    cropper = Cropper(args.crop_mode, args.out)
    rows: list[Row] = []
    hashes: dict[str, str] = {}
    if "devemo" in args.sources:
        build_videos(iter_devemo(args.limit), cropper, rows, hashes)
    if "actors" in args.sources:
        build_videos(iter_ravdess(args.limit), cropper, rows, hashes)
    if "fer" in args.sources:
        build_fer(cropper, rows, args.limit)
        dedupe_fer(rows)
    leak = assert_no_leakage(rows)
    write_outputs(rows, args.out, args.report, args, hashes, leak)


if __name__ == "__main__":
    main()
