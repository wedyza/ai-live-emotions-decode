"""Собрать датасет для дообучения классификатора эмоций из datasets/{devemo,actors,train,test}.

Кропы готовятся ровно тем же путём, что и в сервисе:
видео -> backend.video.extract_frames (10 к/с, <=480 px, JPEG 85) -> YuNet cv-service ->
common.face_preprocessing.prepare_face (режим модели, по умолчанию yunet5_similarity_v1) -> PNG.

Сплиты фиксируются ДО обучения и не пересекаются по людям:
  devemo  — по participant (стратифицированно по меткам, seed);
  actors  — RAVDESS, 3 актёра: по актёру (02 train, 05 val, 19 test);
  fer2013 — Training -> train, PublicTest -> val, PrivateTest -> fer_private_seen
            (уже использован как test в прошлых протоколах, независимым не считается).
  ck+48   — CK+ (лабораторные позированные выражения, кадры пика): по субъекту S### (train/val/test).
Роли: train / val (выбор чекпоинта) / calib (температура и пороги) / test (один раз после заморозки).

Запуск:
  uv run --no-sync python tools/build_finetune_dataset.py [--sources devemo actors fer] [--limit N]
  # v2: строки и кропы v1 переиспользуются как есть (те же сплиты), добавляется только CK+48
  uv run --no-sync python tools/build_finetune_dataset.py --version finetune_v2 --extend finetune_v1 --sources ck
  # v3: + полный RAVDESS (tools/fetch_ravdess.py), сплит по актёрам зафиксирован для всех 24
  uv run --no-sync python tools/build_finetune_dataset.py --version finetune_v3 --extend finetune_v2 --sources ravdess
Результат (не в git): datasets/<version>/{manifest.csv, classes.json, crops/...}
Отчёт (в git):       reports/<version>/{protocol.json, data_report.json}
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
# Полный RAVDESS Video_Speech (tools/fetch_ravdess.py -> $EMO_RAVDESS_DIR/Actor_XX/02-01-*.mp4).
# Эмоция берётся из имени файла (поле EE), а не из каталога; neutral в полном наборе есть.
RAVDESS_EMOTION_CODE = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "angry",
                        "06": "fearful", "07": "disgust", "08": "surprised"}
RAVDESS_FULL_MAP = {**RAVDESS_MAP, "neutral": "neutral"}
# Сплит всех 24 актёров зафиксирован заранее (до докачки и до обучения), чтобы не зависеть от того,
# какие архивы уже скачаны. 02/05 — как в v1; 19 — test v1/v2, уже просмотрен -> test_seen.
# Остальные: seed RAVDESS_SPLIT_SEED, стратификация по полу (нечётный актёр — мужчина, чётный — женщина):
# test 3М+3Ж, val 1М+2Ж (+05), остальные — train.
RAVDESS_SPLIT_SEED = 2026122101
RAVDESS_FULL_SPLIT = {
    "01": "test", "02": "train", "03": "train", "04": "train", "05": "val", "06": "train",
    "07": "train", "08": "train", "09": "train", "10": "train", "11": "val", "12": "train",
    "13": "test", "14": "test", "15": "test", "16": "val", "17": "train", "18": "val",
    "19": "test_seen", "20": "test", "21": "train", "22": "train", "23": "train", "24": "test",
}
FER_MAP = {"angry": "anger", "disgust": "disgust", "fear": "fear", "happy": "happiness",
           "neutral": "neutral", "sad": "sadness", "surprise": "surprise"}
FER_USAGE_SPLIT = {"Training": "train", "PublicTest": "val", "PrivateTest": "fer_private_seen"}
# CK+48 (Kaggle-вариант): 3 последних кадра каждой последовательности, нейтральных кадров нет.
CK_MAP = {"anger": "anger", "contempt": "contempt", "disgust": "disgust", "fear": "fear",
          "happy": "happiness", "sadness": "sadness", "surprise": "surprise"}
CK_FRACTIONS = {"train": 0.60, "val": 0.20, "test": 0.20}
CK_SEED = 2026121001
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


def ravdess_dir() -> Path:
    return Path(os.environ.get("EMO_RAVDESS_DIR", ROOT / "datasets/RAVDESS")).resolve()


def iter_ravdess_full(limit: int | None, known: dict[str, str]) -> Iterator[tuple[Path, Row]]:
    """Полный RAVDESS. known: clip_id -> SHA-256 роликов, уже входящих в базовую версию (их не дублируем)."""
    base = ravdess_dir()
    files = sorted(base.glob("Actor_*/02-01-*.mp4"))[:limit]
    assert files, f"нет роликов в {base}; запустите tools/fetch_ravdess.py"
    for p in files:
        # 02-01-EE-II-SS-RR-AA: modality(02=video-only), channel(01=speech), emotion, intensity, statement, repetition, actor
        parts = p.stem.split("-")
        actor = parts[6]
        if p.stem in known:
            # Тот же ролик уже есть (datasets/actors): проверяем, что файл идентичен, и не берём повторно.
            assert sha256_file(p) == known[p.stem], f"{p.name} отличается от ролика базовой версии"
            continue
        source_label = RAVDESS_EMOTION_CODE[parts[2]]
        yield p, Row(
            source="ravdess", subject=f"ravdess:{actor}", clip_id=p.stem, split=RAVDESS_FULL_SPLIT[actor],
            label=RAVDESS_FULL_MAP[source_label], source_label=source_label,
            source_file=f"RAVDESS/{p.relative_to(base).as_posix()}", frame_index=-1, timestamp_ms=-1,
            intensity={"01": "normal", "02": "strong"}[parts[3]],
            extra={"statement": parts[4], "repetition": parts[5], "gender": "male" if int(actor) % 2 else "female"})


def resplit_ravdess(rows: list[Row]) -> int:
    """Строки RAVDESS базовой версии -> сплит RAVDESS_FULL_SPLIT. Допустимо только test -> test_seen (актёр 19)."""
    moved = 0
    for r in rows:
        if r.source != "ravdess":
            continue
        new = RAVDESS_FULL_SPLIT[r.subject.split(":")[1]]
        if new != r.split:
            assert (r.split, new) == ("test", "test_seen"), f"{r.subject}: {r.split} -> {new} запрещено"
            r.split = new
            moved += 1
    return moved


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


def build_ck(cropper: Cropper, rows: list[Row], hashes: dict[str, str], limit: int | None) -> None:
    """CK+48: 48x48 L, уже вырезанные лица -> тот же путь, что FER (upscale 256, JPEG 95, YuNet, prepare_face)."""
    base = ROOT / "datasets/CK+48"
    files = sorted(base.glob("*/*.png"))
    if limit:
        files = files[::max(len(files) // limit, 1)][:limit]
    # S010_004_00000017.png -> субъект S010, последовательность S010_004, кадр 17
    by_subject: dict[str, Counter] = defaultdict(Counter)
    seq_label: dict[str, str] = {}
    for p in files:
        subj, seq = p.stem.split("_")[0], "_".join(p.stem.split("_")[:2])
        if seq not in seq_label:
            seq_label[seq] = p.parent.name
            by_subject[subj][p.parent.name] += 1
        assert seq_label[seq] == p.parent.name, f"последовательность {seq} в разных классах"
    split = split_subjects(by_subject, CK_FRACTIONS, CK_SEED)
    for p in files:
        hashes[p.relative_to(ROOT / "datasets").as_posix()] = sha256_file(p)
        subj, seq_no, frame = p.stem.split("_")
        with Image.open(p) as im:
            gray = np.asarray(im.convert("L"))
        up = Image.fromarray(gray).convert("RGB").resize((FER_UPSCALE, FER_UPSCALE), Image.BICUBIC)
        buf = io.BytesIO()
        up.save(buf, "JPEG", quality=95)
        r = Row(source="ck", subject=f"ck:{subj}", clip_id=f"{subj}_{seq_no}", split=split[subj],
                label=CK_MAP[p.parent.name], source_label=p.parent.name,
                source_file=p.relative_to(ROOT / "datasets").as_posix(), frame_index=int(frame), timestamp_ms=0,
                extra={"pixel_sha256": hashlib.sha256(gray.tobytes()).hexdigest()})
        rows.append(cropper.crop(buf.getvalue(), r, f"ck/{p.parent.name}/{p.stem}_f0.png"))
    log.info("ck+48: %d кадров, %d субъектов", len(files), len(by_subject))


def load_extended(version: str, out_dir: Path) -> tuple[list[Row], dict, Path]:
    """Строки прошлой версии без пересборки: проверка SHA манифеста, crop_path -> относительно out_dir."""
    prev_dir, prev_report = ROOT / "datasets" / version, ROOT / "reports" / version
    protocol = json.loads((prev_report / "protocol.json").read_text(encoding="utf-8"))
    assert sha256_file(prev_dir / "manifest.csv") == protocol["manifest_sha256"], f"{version}/manifest.csv изменён"
    rel = Path(os.path.relpath(prev_dir, out_dir)).as_posix()
    rows: list[Row] = []
    with (prev_dir / "manifest.csv").open(encoding="utf-8") as f:
        for d in csv.DictReader(f):
            d["extra"] = json.loads(d["extra"])
            for k in ("frame_index", "timestamp_ms", "face_px", "n_faces"):
                d[k] = int(d[k])
            for k in ("det_score", "agreement"):
                d[k] = float(d[k]) if d[k] else None
            d["label"] = d["label"] or None
            if d["crop_path"]:
                d["crop_path"] = f"{rel}/{d['crop_path']}"
            rows.append(Row(**d))
    return rows, protocol, prev_dir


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


def write_outputs(rows: list[Row], out_dir: Path, report_dir: Path, args, hashes: dict[str, str], leak: dict,
                  base_protocol: dict | None = None) -> None:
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
        "dataset_version": args.version,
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
        "dataset_version": args.version,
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
        "args": {"sources": args.sources, "limit": args.limit, "extend": args.extend},
    }
    if base_protocol is not None:
        # Расширение: всё про прежние источники наследуется дословно, добавляются только новые.
        protocol = {**{k: v for k, v in base_protocol.items() if k != "preregistration"},
                    "dataset_version": args.version, "extends": {
                        "version": args.extend, "manifest_sha256": base_protocol["manifest_sha256"],
                        "note": "строки, сплиты и кропы прошлой версии взяты без изменений (crop_path ведёт в её каталог)"},
                    "source_files_sha256": {**base_protocol["source_files_sha256"], **hashes},
                    "manifest_sha256": manifest_sha,
                    "args": {"sources": args.sources, "limit": args.limit, "extend": args.extend}}
    if "ck" in args.sources:
        protocol["label_mapping"]["ck"] = CK_MAP
        protocol["preprocessing"]["ck"] = f"48x48 L -> RGB -> bicubic {FER_UPSCALE} -> JPEG 95 (как fer2013)"
        protocol["splits"]["ck"] = {"by": "subject S###", "fractions": CK_FRACTIONS, "seed": CK_SEED,
                                    "method": "greedy label-stratified (по последовательностям)"}
        protocol["roles"]["test"] = protocol["roles"]["test"] + "; ck test — новый независимый holdout"
        protocol["limitations"] = protocol["limitations"] + [
            "CK+: позированные лабораторные выражения пиковой интенсивности, ~120 молодых людей, серые 48x48 — "
            "далеко от домена вебкамеры; успех на CK+ не означает успеха на живом видео.",
            "CK+48 не содержит neutral; 3 кадра на последовательность почти одинаковы (сплит по субъекту).",
            "Пересечение CK+ с данными предобучения HSEmotion (AffectNet/VGGFace2) неизвестно.",
        ]
    if "ravdess" in args.sources:
        protocol["label_mapping"]["ravdess"] = {
            **RAVDESS_FULL_MAP, "_note": "метка из поля EE имени файла: " + json.dumps(RAVDESS_EMOTION_CODE)}
        protocol["preprocessing"]["ravdess"] = (
            "tools/fetch_ravdess.py: Video_Speech, только modality=02 (video-only; 01 — те же кадры со звуком); "
            "далее как все видео. Ролики, уже бывшие в datasets/actors, не дублируются (SHA-256 сверен)")
        protocol["splits"]["ravdess"] = {
            "by": "actor", "assignment": RAVDESS_FULL_SPLIT, "seed": RAVDESS_SPLIT_SEED,
            "method": "02/05 как в v1; 19 -> test_seen; остальные: seeded shuffle, стратификация по полу "
                      "(test 3М+3Ж, val 1М+2Ж, остальные train); зафиксировано для всех 24 актёров до докачки",
            "zip_checksums": "reports/ravdess/sources.json"}
        protocol["roles"]["test_seen"] = ("ravdess актёр 19: был test в finetune_v1/v2 и просмотрен; "
                                          "не независим, только для сравнения")
        protocol["roles"]["test"] = protocol["roles"]["test"].replace(
            "ravdess actor 19", "ravdess актёры " + ", ".join(a for a, s in RAVDESS_FULL_SPLIT.items() if s == "test"))
        protocol["limitations"] = [x for x in protocol["limitations"] if not x.startswith("RAVDESS: всего 3")] + [
            "RAVDESS: 24 профессиональных актёра (21–33 года, в основном белые североамериканцы), студия, "
            "фронтальный свет, однородный фон — домен заметно чище вебкамеры.",
            "RAVDESS Speech: актёры произносят фразу — движения рта смешаны с выражением; часть кадров окна "
            "может быть ближе к нейтральному лицу.",
            "RAVDESS: neutral только normal-интенсивности (4 ролика на актёра против 8 у остальных); calm исключён.",
            "RAVDESS: позированные (acted) выражения, не спонтанные.",
            "RAVDESS: лицензия CC BY-NC-SA 4.0 — только некоммерческое использование; веса, обученные на нём, "
            "наследуют это ограничение.",
            "finetune_v2 test (devemo, ck, ravdess 19) уже просмотрен; переразметка devemo/ck test — решение команды.",
        ]
        present = sorted({r.subject.split(":")[1] for r in rows if r.source == "ravdess" and r.status == "ok"})
        protocol["splits"]["ravdess"]["actors_present"] = present
    (report_dir / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ("crops_ok_by_source_split_label", "status_counts", "leakage_check")},
                     indent=1, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", choices=["devemo", "actors", "fer", "ck", "ravdess"],
                   default=["devemo", "actors", "fer"])
    p.add_argument("--version", default=DATASET_VERSION)
    p.add_argument("--extend", default=None, help="взять строки и кропы этой версии без пересборки (например finetune_v1)")
    p.add_argument("--crop-mode", choices=[ALIGNED, BBOX], default=ALIGNED)
    p.add_argument("--limit", type=int, default=None, help="для быстрой проверки: столько файлов из каждого источника")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args()
    args.out = args.out or ROOT / "datasets" / args.version
    args.report = args.report or ROOT / "reports" / args.version
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("cv_service", "common"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    cropper = Cropper(args.crop_mode, args.out)
    rows: list[Row] = []
    hashes: dict[str, str] = {}
    base_protocol = None
    if args.extend:
        rows, base_protocol, _ = load_extended(args.extend, args.out)
        prev_sources = {r.source for r in rows}
        cli_to_source = {"devemo": "devemo", "actors": "ravdess", "fer": "fer2013", "ck": "ck"}
        assert not {s for s in args.sources if cli_to_source.get(s) in prev_sources}, "источники прошлой версии уже включены"
    if "devemo" in args.sources:
        build_videos(iter_devemo(args.limit), cropper, rows, hashes)
    if "actors" in args.sources:
        build_videos(iter_ravdess(args.limit), cropper, rows, hashes)
    if "fer" in args.sources:
        build_fer(cropper, rows, args.limit)
        dedupe_fer(rows)
    if "ck" in args.sources:
        build_ck(cropper, rows, hashes, args.limit)
    if "ravdess" in args.sources:
        assert "actors" not in args.sources, "actors (3 актёра) и ravdess (полный) вместе не берутся"
        prev_hashes = base_protocol["source_files_sha256"] if base_protocol else {}
        known = {Path(k).stem: v for k, v in prev_hashes.items() if k.startswith("actors/")}
        log.info("ravdess: перенесено в test_seen %d строк", resplit_ravdess(rows))
        build_videos(iter_ravdess_full(args.limit, known), cropper, rows, hashes)
    leak = assert_no_leakage(rows)
    write_outputs(rows, args.out, args.report, args, hashes, leak, base_protocol)


if __name__ == "__main__":
    main()
