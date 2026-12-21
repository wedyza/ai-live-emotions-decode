"""Дообучение головы классификатора эмоций на datasets/<dataset> по протоколу reports/<dataset>/protocol.json.

Backbone (EfficientNet-B0 из models/emotion_reliable) заморожен и общий для reliable/consensus/reference,
поэтому признаки (1280, оригинал + зеркало) считаются один раз, а головы обучаются и оцениваются на них.

  uv run --no-sync python tools/finetune_v1_head.py features   # ~кэш признаков всех ok-кропов
  uv run --no-sync python tools/finetune_v1_head.py train      # выбор на val, калибровка на calib, заморозка
  uv run --no-sync python tools/finetune_v1_head.py test       # ОДИН раз: devemo/ravdess test + fer_private_seen
  ... --dataset finetune_v2 <команда>                          # v2: + CK+48, признаки v1 переиспользуются
  ... --dataset finetune_v3 <команда>                          # v3: полный RAVDESS, варианты долей доменов (A/B)
  ... --dataset finetune_v3 --experiment finetune_v3_1 train|test  # v3.1: L2-SP, 3 seed, calib RAVDESS, policy v2

Результаты: datasets/<dataset>/candidate/ (веса, не в git), reports/<dataset>/*.json (в git).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["ORT_DISABLE_TELEMETRY"] = "1"
ROOT = Path(__file__).resolve().parents[1]
for src in ["libs/common/src", "ai-service/src"]:
    sys.path.insert(0, str(ROOT / src))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnx import numpy_helper  # noqa: E402
from PIL import Image  # noqa: E402

ort.disable_telemetry_events()

CLASSES = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
NEGATIVE = ["anger", "disgust", "fear", "sadness"]
BASE_MODELS = {"reliable": ROOT / "models/emotion_reliable", "consensus": ROOT / "models/emotion_consensus"}
# Значения v1 по умолчанию: в его предрегистрации этих ключей нет.
V1_SHARES = {"devemo": 0.4, "ravdess": 0.2, "fer2013": 0.4}
V1_SELECTION = ["devemo", "ravdess"]


def configure(dataset: str, experiment: str | None = None) -> None:
    """experiment — отдельный протокол поверх того же датасета (reports/<experiment>, candidate_<experiment>)."""
    global DATASET, DATA, REPORT, CAND, FEATURES, PROTOCOL, PRE, SEED
    experiment = experiment or dataset
    DATASET = dataset
    DATA = ROOT / "datasets" / dataset
    REPORT = ROOT / "reports" / experiment
    CAND = DATA / ("candidate" if experiment == dataset else f"candidate_{experiment}")
    FEATURES = DATA / "features.npz"
    PROTOCOL = json.loads((REPORT / "protocol.json").read_text(encoding="utf-8"))
    assert PROTOCOL.get("dataset_version", dataset) == dataset, "протокол относится к другому датасету"
    PRE = PROTOCOL["preregistration"]
    SEED = PRE["training"]["seed"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest() -> list[dict]:
    with (DATA / "manifest.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    overrides = {k: v for k, v in PRE.get("split_overrides", {}).items() if not k.startswith("_")}
    for r in rows:
        if r["subject"] in overrides:
            assert (r["split"], overrides[r["subject"]]) == ("train", "calib"), f"{r['subject']}: разрешено только train -> calib"
            r["split"] = overrides[r["subject"]]
    for r in rows:
        r["y"] = CLASSES.index(r["label"])
        r["agreement"] = float(r["agreement"]) if r["agreement"] else 1.0
    return rows


# ---------------------------------------------------------------- признаки
def embedding_session(model_path: Path) -> tuple[ort.InferenceSession, str]:
    m = onnx.load(model_path)
    assert m.graph.node[-1].op_type == "Gemm"
    emb = m.graph.node[-1].input[0]
    m.graph.output.append(onnx.helper.make_tensor_value_info(emb, onnx.TensorProto.FLOAT, [1, 1280]))
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]), emb


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_input(face: np.ndarray) -> np.ndarray:
    # Ровно как LocalEmotionModel: PIL bilinear до 224, /255, ImageNet-нормализация, NCHW.
    im = Image.fromarray(face).convert("RGB").resize((224, 224), resample=Image.Resampling.BILINEAR)
    a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


def reused_features() -> dict[str, np.ndarray]:
    """Признаки прошлой версии (тот же backbone, те же кропы): ключ — crop_path в терминах текущей версии."""
    ext = PROTOCOL.get("extends")
    if not ext:
        return {}
    prev = ROOT / "datasets" / ext["version"]
    d = np.load(prev / "features.npz")
    assert str(d["manifest_sha256"]) == ext["manifest_sha256"] == sha(prev / "manifest.csv")
    assert Path(str(d["backbone_model"])).resolve() == BASE_MODELS["reliable"].resolve()
    rel = Path(os.path.relpath(prev, DATA)).as_posix()
    return {f"{rel}/{c}": f for c, f in zip(d["crop_path"], d["features"])}


def cmd_features() -> None:
    rows = read_manifest()
    session, emb = embedding_session(BASE_MODELS["reliable"] / "model.onnx")
    feats = np.zeros((len(rows), 2, 1280), np.float32)
    reuse = reused_features()
    print(f"переиспользовано из прошлой версии: {sum(r['crop_path'] in reuse for r in rows)}/{len(rows)}", flush=True)
    start = time.perf_counter()
    for i, r in enumerate(rows):
        if r["crop_path"] in reuse:
            feats[i] = reuse[r["crop_path"]]
            continue
        face = np.asarray(Image.open(DATA / r["crop_path"]).convert("RGB"))
        for v, view in enumerate([face, np.ascontiguousarray(face[:, ::-1])]):
            feats[i, v] = session.run([emb], {"input": to_input(view)})[0][0]
        if i % 2000 == 0:
            print(f"{i}/{len(rows)} {time.perf_counter() - start:.0f}s", flush=True)
    assert np.isfinite(feats).all()
    np.savez_compressed(FEATURES, features=feats, crop_path=np.array([r["crop_path"] for r in rows]),
                        manifest_sha256=sha(DATA / "manifest.csv"), backbone_model=str(BASE_MODELS["reliable"]))
    print("saved", FEATURES, feats.shape)


def load_features():
    rows = read_manifest()
    d = np.load(FEATURES)
    assert str(d["manifest_sha256"]) == sha(DATA / "manifest.csv"), "manifest изменился: пересчитайте features"
    assert list(d["crop_path"]) == [r["crop_path"] for r in rows]
    return rows, d["features"]


# ---------------------------------------------------------------- головы и метрики
def head_from_onnx(path: Path) -> tuple[np.ndarray, np.ndarray]:
    init = {i.name: numpy_helper.to_array(i) for i in onnx.load(path).graph.initializer}
    w, b = init["classifier.weight"], init["classifier.bias"]
    # Gemm в экспорте: transB=1, W: (8, 1280).
    assert w.shape == (8, 1280)
    return w.astype(np.float64), b.astype(np.float64)


def logits(head, feats):  # feats (n, 2, 1280) -> (n, 2, 8)
    w, b = head
    return feats.astype(np.float64) @ w.T + b


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


def decide(z2: np.ndarray, policy: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Векторная копия ReliableEmotionModel.predict_decision (policy v1/v2)."""
    orig, flip = z2[:, 0], z2[:, 1]
    probs = softmax((orig + flip) / (2 * float(policy["temperature"])))
    label = probs.argmax(1)
    top = np.sort(probs, 1)
    supported = set(policy.get("supported_classes", CLASSES))
    thr = policy.get("class_thresholds") if policy["version"] == 2 else None
    required = np.array([
        (policy["min_score"] if thr is None else (thr.get(CLASSES[k]) if thr.get(CLASSES[k]) is not None else np.nan))
        for k in label], float)
    ok_class = np.array([CLASSES[k] in supported for k in label]) & ~np.isnan(required)
    agree = orig.argmax(1) == flip.argmax(1)
    need = np.maximum(float(policy["min_score"]), np.nan_to_num(required, nan=2.0))
    accepted = ok_class & agree & (top[:, -1] >= need) & (top[:, -1] - top[:, -2] >= float(policy["min_margin"]))
    return label, accepted, probs


def wilson(k: int, n: int, z: float = 1.96) -> float:
    if not n:
        return 0.0
    p = k / n
    return float((p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def raw_metrics(y: np.ndarray, pred: np.ndarray, min_count: int = 1) -> dict:
    labels = [c for c in range(8) if (y == c).sum() >= min_count]
    f1s, recalls, per = [], [], {}
    for c in labels:
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum()); fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1); recalls.append(rec)
        per[CLASSES[c]] = {"n": int((y == c).sum()), "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
    cm = np.zeros((8, 8), int)
    np.add.at(cm, (y, pred), 1)
    neg = [per[c]["recall"] for c in NEGATIVE if c in per]
    return {"n": int(len(y)), "classes_scored": [CLASSES[c] for c in labels],
            "negative_recall_mean": round(float(np.mean(neg)), 4) if neg else None,
            "accuracy": round(float((pred == y).mean()), 4) if len(y) else None,
            "macro_f1": round(float(np.mean(f1s)), 4) if f1s else None,
            "balanced_accuracy": round(float(np.mean(recalls)), 4) if recalls else None,
            "per_class": per, "confusion_rows_true_cols_pred": cm.tolist()}


def selective_metrics(y, label, accepted) -> dict:
    n = int(accepted.sum()); k = int((label[accepted] == y[accepted]).sum())
    per = {}
    for c in range(8):
        m = accepted & (label == c)
        if m.sum():
            per[CLASSES[c]] = {"accepted": int(m.sum()), "correct": int((y[m] == c).sum())}
    return {"coverage": round(n / len(y), 4) if len(y) else None, "accepted": n, "correct": k,
            "precision_among_answers": round(k / n, 4) if n else None, "wilson_lower": round(wilson(k, n), 4),
            "per_predicted_class": per}


def clip_level(rows_idx, rows, z2):
    groups = defaultdict(list)
    for j, i in enumerate(rows_idx):
        groups[(rows[i]["source"], rows[i]["clip_id"])].append(j)
    keys = sorted(groups)
    zc = np.stack([z2[groups[k]].mean(0) for k in keys])
    yc = np.array([rows[rows_idx[groups[k][0]]]["y"] for k in keys])
    return zc, yc


def evaluate(name_to_head, name_to_policy, rows, feats, idx, video: bool) -> dict:
    y = np.array([rows[i]["y"] for i in idx])
    out = {}
    for name, head in name_to_head.items():
        z2 = logits(head, feats[idx])
        pred = z2.mean(1).argmax(1)
        res = {"raw": raw_metrics(y, pred)}
        if name in name_to_policy:
            label, acc, _ = decide(z2, name_to_policy[name])
            res["selective"] = selective_metrics(y, label, acc)
        if video:
            zc, yc = clip_level(idx, rows, z2)
            res["clip_raw"] = raw_metrics(yc, zc.mean(1).argmax(1))
        out[name] = res
    return out


def split_idx(rows, source, split):
    return np.array([i for i, r in enumerate(rows) if r["source"] == source and r["split"] == split], int)


# ---------------------------------------------------------------- обучение
def share_variants() -> dict[str, dict[str, float]]:
    """Предрегистрированные варианты долей доменов; домены с долей 0 в обучение не входят."""
    t = PRE["training"]
    variants = t.get("domain_share_variants") or {"default": t.get("domain_shares", V1_SHARES)}
    out = {k: {s: f for s, f in v.items() if f > 0} for k, v in variants.items()}
    assert all(abs(sum(v.values()) - 1) < 1e-9 for v in out.values()), "доли варианта должны давать 1"
    return out


def regularizers() -> list[dict]:
    t = PRE["training"]
    return t.get("regularizers") or [{"kind": "kl", "weight": lam} for lam in t["lambda_grid"]]


def reg_name(reg: dict) -> str:
    return f"lambda={reg['weight']}" if "regularizers" not in PRE["training"] else f"{reg['kind']}={reg['weight']}"


def train_heads(rows, feats, init_head, share: dict[str, float], variant: str, seed: int):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(max(os.cpu_count() or 2, 2) // 2)
    tr = np.concatenate([split_idx(rows, s, "train") for s in share])
    x = torch.tensor(feats[tr].reshape(-1, 1280), dtype=torch.float32)  # оригинал и зеркало — отдельные примеры
    y = torch.tensor(np.repeat([rows[i]["y"] for i in tr], 2))
    src = np.repeat([rows[i]["source"] for i in tr], 2)
    agree = np.repeat([rows[i]["agreement"] for i in tr], 2)
    weights = np.zeros(len(y))
    for s, frac in share.items():
        m = src == s
        counts = np.bincount(y.numpy()[m], minlength=8).astype(float)
        w = 1 / np.sqrt(np.maximum(counts[y.numpy()[m]], 1)) * (agree[m] if s == "devemo" else 1.0)
        weights[m] = frac * w / w.sum()
    sampling = torch.tensor(weights, dtype=torch.float64)

    w0, b0 = init_head
    base = torch.nn.Linear(1280, 8)
    with torch.no_grad():
        base.weight.copy_(torch.tensor(w0)); base.bias.copy_(torch.tensor(b0))
    with torch.no_grad():
        teacher = torch.softmax(base(x) / 2, 1)
    tcfg = PRE["training"]
    w0t, b0t = base.weight.detach().clone(), base.bias.detach().clone()
    wn, bn = float((w0t ** 2).sum()), max(float((b0t ** 2).sum()), 1e-6)
    results = []
    for reg in regularizers():
        lam = reg["weight"]
        h = copy.deepcopy(base)
        opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=0.01)
        gen = torch.Generator().manual_seed(seed)
        for step in range(1, max(tcfg["step_checkpoints"]) + 1):
            ids = torch.multinomial(sampling, 256, replacement=True, generator=gen)
            z = h(x[ids])
            ce = torch.nn.functional.cross_entropy(z, y[ids], label_smoothing=0.1)
            if reg["kind"] == "kl":
                penalty = torch.nn.functional.kl_div(torch.log_softmax(z / 2, 1), teacher[ids], reduction="batchmean") * 4
            else:  # l2sp: к исходной голове, нормировано на её норму
                penalty = ((h.weight - w0t) ** 2).sum() / wn + ((h.bias - b0t) ** 2).sum() / bn
            loss = ce + lam * penalty
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0); opt.step()
            if step in tcfg["step_checkpoints"]:
                hw = (h.weight.detach().numpy().astype(np.float64), h.bias.detach().numpy().astype(np.float64))
                results.append({"variant": variant, "reg": reg_name(reg), "seed": seed, "step": step, "head": hw,
                                "ce": round(ce.item(), 4)})
                print(f"{variant} {reg_name(reg)} seed={seed} step={step} loss={loss.item():.4f} ce={ce.item():.4f}", flush=True)
    return results, {"train_crops": int(len(tr)), "train_examples_with_flips": int(len(y))}


def selection_score(head, rows, feats) -> dict:
    out = {}
    domains = PRE["selection_metric"].get("domains", V1_SELECTION)
    for s in dict.fromkeys([*domains, "fer2013"]):
        idx = split_idx(rows, s, "val")
        y = np.array([rows[i]["y"] for i in idx])
        pred = logits(head, feats[idx]).mean(1).argmax(1)
        out[s] = raw_metrics(y, pred, min_count=5)["macro_f1"]
    out["S"] = round(float(np.mean([out[s] for s in domains])), 4)
    return out


def calibrate(head, rows, feats) -> dict:
    from scipy.optimize import minimize_scalar
    ccfg = PRE["calibration"]
    idx = np.concatenate([split_idx(rows, s, "calib") for s in ccfg.get("sources", ["devemo"])])
    y = np.array([rows[i]["y"] for i in idx])
    z2 = logits(head, feats[idx])
    zm = z2.mean(1)

    def nll(t):
        return -float(np.log(np.maximum(softmax(zm / t)[np.arange(len(y)), y], 1e-12)).mean())
    T = float(minimize_scalar(nll, bounds=(0.25, 8), method="bounded").x)
    supported = [c for c in CLASSES if c != "contempt"]
    grid = [.35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .98]
    table, ok = [], []
    for cut in grid:
        pol = {"version": 1, "temperature": T, "min_score": cut, "min_margin": 0.0, "supported_classes": supported}
        label, acc, _ = decide(z2, pol)
        n = int(acc.sum()); k = int((label[acc] == y[acc]).sum())
        row = {"threshold": cut, "accepted": n, "correct": k, "precision": round(k / n, 4) if n else None,
               "wilson_lower": round(wilson(k, n), 4), "coverage": round(n / len(y), 4)}
        table.append(row)
        if n >= 20 and k / n >= 0.9 and wilson(k, n) >= 0.75:
            ok.append(row)
    if ccfg.get("policy_version", 1) == 2:
        # Пороги по классам: минимальный порог (макс. coverage), при котором предсказания класса надёжны.
        label_by_cut = {cut: decide(z2, {"version": 1, "temperature": T, "min_score": cut, "min_margin": 0.0,
                                         "supported_classes": supported})[:2] for cut in grid}
        per_class, thresholds = {}, {}
        for ci, c in enumerate(CLASSES):
            rows_c = []
            for cut in grid:
                label, acc = label_by_cut[cut]
                m = acc & (label == ci)
                n = int(m.sum()); k = int((y[m] == ci).sum())
                rows_c.append({"threshold": cut, "accepted": n, "correct": k,
                               "precision": round(k / n, 4) if n else None, "wilson_lower": round(wilson(k, n), 4)})
            good = [r for r in rows_c if c in supported and r["accepted"] >= 20
                    and r["correct"] / r["accepted"] >= 0.9 and wilson(r["correct"], r["accepted"]) >= 0.75]
            thresholds[c] = min(r["threshold"] for r in good) if good else None
            per_class[c] = rows_c
        active = [c for c in CLASSES if thresholds[c] is not None]
        label, acc, _ = decide(z2, {"version": 2, "temperature": T, "min_score": min([thresholds[c] for c in active], default=0.98),
                                    "min_margin": 0.0, "supported_classes": active, "class_thresholds": thresholds})
        n = int(acc.sum()); k = int((label[acc] == y[acc]).sum())
        return {"temperature": T, "nll_before": nll(1.0), "nll_after": nll(T), "calib_n": int(len(y)),
                "policy_version": 2, "class_thresholds": thresholds, "per_class_table": per_class,
                "min_score": min([thresholds[c] for c in active], default=0.98), "supported_classes": active,
                "calib_overall": {"accepted": n, "correct": k, "precision": round(k / n, 4) if n else None,
                                  "wilson_lower": round(wilson(k, n), 4), "coverage": round(n / len(y), 4)}}
    chosen = max(ok, key=lambda r: (r["accepted"], r["wilson_lower"])) if ok else None
    return {"temperature": T, "nll_before": nll(1.0), "nll_after": nll(T), "calib_n": int(len(y)),
            "threshold_table": table, "min_score": chosen["threshold"] if chosen else 0.98,
            "evidence": chosen or "insufficient_evidence", "supported_classes": supported}


def write_candidate(head, cal, share: dict[str, float]) -> dict:
    CAND.mkdir(parents=True, exist_ok=True)
    m = onnx.load(BASE_MODELS["reliable"] / "model.onnx")
    w, b = head
    for i, init in enumerate(m.graph.initializer):
        if init.name == "classifier.weight":
            m.graph.initializer[i].CopyFrom(numpy_helper.from_array(w.astype(np.float32), "classifier.weight"))
        if init.name == "classifier.bias":
            m.graph.initializer[i].CopyFrom(numpy_helper.from_array(b.astype(np.float32), "classifier.bias"))
    onnx.checker.check_model(m)
    onnx.save(m, CAND / "model.onnx")
    meta = json.loads((BASE_MODELS["reliable"] / "model.onnx.json").read_text())
    sources = "+".join(share)
    meta["adaptation"] = f"frozen backbone, linear head fine-tuned on {DATASET} ({sources}), init from emotion_reliable"
    (CAND / "model.onnx.json").write_text(json.dumps(meta, indent=2))
    version = cal.get("policy_version", 1)
    policy = {"version": version, "classes": CLASSES, "crop": meta["crop"], "model_sha256": sha(CAND / "model.onnx"),
              "supported_classes": cal["supported_classes"], "temperature": cal["temperature"],
              "min_score": cal["min_score"], "min_margin": 0.0, "require_flip_agreement": True,
              **({"class_thresholds": cal["class_thresholds"]} if version == 2 else {}),
              "calibration": {k: v for k, v in cal.items() if k not in ("supported_classes", "class_thresholds")},
              "dataset": DATASET, "experiment": REPORT.name, "test_used": False}
    (CAND / "policy.json").write_text(json.dumps(policy, indent=2, ensure_ascii=False))
    return policy


def verify_export(rows, feats, head, policy) -> dict:
    """Реальный ai-service ReliableEmotionModel на кропах val против расчёта по признакам."""
    from ai_service.reliable_emotion_model import ReliableEmotionModel
    model = ReliableEmotionModel(CAND)
    idx = split_idx(rows, "devemo", "val")[::12][:20]
    z2 = logits(head, feats[idx])
    label, acc, probs = decide(z2, policy)
    maxdiff, agree = 0.0, 0
    for j, i in enumerate(idx):
        face = np.asarray(Image.open(DATA / rows[i]["crop_path"]).convert("RGB"))
        d = model.predict_decision(face)
        maxdiff = max(maxdiff, float(np.abs(d.scores - probs[j]).max()))
        agree += int(d.accepted == bool(acc[j]) and d.label == CLASSES[label[j]])
    assert maxdiff < 1e-3 and agree == len(idx), (maxdiff, agree, len(idx))
    return {"checked": int(len(idx)), "max_abs_prob_diff": maxdiff, "decisions_match": agree}


def cmd_train() -> None:
    rows, feats = load_features()
    rel_head = head_from_onnx(BASE_MODELS["reliable"] / "model.onnx")
    base_sel = selection_score(rel_head, rows, feats)
    print("reliable on val:", base_sel, flush=True)
    variants = share_variants()
    seeds = PRE["training"].get("seeds", [SEED])
    results, info = [], {}
    for name, share in variants.items():
        for seed in seeds:
            res, info[name] = train_heads(rows, feats, rel_head, share, name, seed)
            results += res
    # Кандидат точки сетки = среднее весов голов по seed (для линейной головы = среднее логитов).
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        groups[(r["variant"], r["reg"], r["step"])].append(r)
    history = []
    best = {"name": "emotion_reliable_head", "score": base_sel, "head": rel_head, "variant": None}
    for (variant, reg, step), rs in groups.items():
        head = (np.mean([r["head"][0] for r in rs], 0), np.mean([r["head"][1] for r in rs], 0))
        s = selection_score(head, rows, feats)
        per_seed = [selection_score(r["head"], rows, feats)["S"] for r in rs]
        allowed = s["fer2013"] >= base_sel["fer2013"] - 0.02
        history.append({"variant": variant, "reg": reg, "step": step, **s, "fer_constraint_ok": allowed,
                        "S_per_seed": per_seed, "S_seed_std": round(float(np.std(per_seed)), 4),
                        "ce_per_seed": [r["ce"] for r in rs],
                        "rel_weight_change": round(float(np.linalg.norm(head[0] - rel_head[0]) / np.linalg.norm(rel_head[0])), 4)})
        print(history[-1], flush=True)
        if allowed and s["S"] > best["score"]["S"]:
            prefix = "" if len(variants) == 1 else f"{variant}:"
            best = {"name": f"{prefix}{reg},step={step}", "score": s, "head": head, "variant": variant}
    if len(variants) == 1:
        info = next(iter(info.values()))
    print("CHOSEN:", best["name"], best["score"], flush=True)
    cal = calibrate(best["head"], rows, feats)
    chosen_share = variants[best["variant"]] if best["variant"] else {}
    policy = write_candidate(best["head"], cal, chosen_share or {"emotion_reliable": 1.0})
    export = verify_export(rows, feats, best["head"], policy)
    rel_policy = json.loads((BASE_MODELS["reliable"] / "policy.json").read_text())
    val = {}
    domains = PRE["selection_metric"].get("domains", V1_SELECTION)
    for s in dict.fromkeys([*domains, *chosen_share, "fer2013"]):
        val[s] = evaluate({"reliable": rel_head, "candidate": best["head"]},
                          {"reliable": rel_policy, "candidate": policy}, rows, feats, split_idx(rows, s, "val"), s != "fer2013")
    report = {"chosen": best["name"], "chosen_share_variant": best["variant"], "variant": "E (recalibration only)" if best["name"] == "emotion_reliable_head" else "A (new head)",
              "selection_reliable_head": base_sel, "selection_chosen": best["score"], "history": history, **info,
              "calibration": cal, "export_check": export, "val_report": val,
              "candidate_sha256": {p.name: sha(p) for p in sorted(CAND.glob("*")) if p.suffix in (".onnx", ".json")},
              "test_used": False}
    (REPORT / "training_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("FROZEN. candidate:", report["candidate_sha256"], flush=True)


def cmd_test() -> None:
    out = REPORT / "test_report.json"
    if out.exists():
        raise SystemExit(f"test уже вычислен один раз ({out}); повторная оценка запрещена протоколом")
    train_report = json.loads((REPORT / "training_report.json").read_text(encoding="utf-8"))
    for name, h in train_report["candidate_sha256"].items():
        assert sha(CAND / name) == h, f"кандидат изменён после заморозки: {name}"
    rows, feats = load_features()
    heads = {"reliable": head_from_onnx(BASE_MODELS["reliable"] / "model.onnx"),
             "consensus": head_from_onnx(BASE_MODELS["consensus"] / "model.onnx")}
    policies = {"reliable": json.loads((BASE_MODELS["reliable"] / "policy.json").read_text()),
                "consensus": json.loads((BASE_MODELS["consensus"] / "policy.json").read_text())}
    prev = PROTOCOL.get("extends", {}).get("version")
    if prev and (ROOT / "datasets" / prev / "candidate/model.onnx").exists():
        heads[f"{prev}_candidate"] = head_from_onnx(ROOT / "datasets" / prev / "candidate/model.onnx")
        policies[f"{prev}_candidate"] = json.loads((ROOT / "datasets" / prev / "candidate/policy.json").read_text())
    parent = PROTOCOL.get("derived_from", {}).get("experiment")
    if parent and (DATA / "candidate/model.onnx").exists() and CAND != DATA / "candidate":
        heads[f"{parent}_candidate"] = head_from_onnx(DATA / "candidate/model.onnx")
        policies[f"{parent}_candidate"] = json.loads((DATA / "candidate/policy.json").read_text())
    heads["candidate"] = head_from_onnx(CAND / "model.onnx")
    policies["candidate"] = json.loads((CAND / "policy.json").read_text())
    res = {"devemo_test": evaluate(heads, policies, rows, feats, split_idx(rows, "devemo", "test"), True),
           "ravdess_test": evaluate(heads, policies, rows, feats, split_idx(rows, "ravdess", "test"), True),
           **({"ravdess_test_seen": evaluate(heads, policies, rows, feats, split_idx(rows, "ravdess", "test_seen"), True)}
              if len(split_idx(rows, "ravdess", "test_seen")) else {}),
           "fer_private_seen": evaluate(heads, policies, rows, feats, split_idx(rows, "fer2013", "fer_private_seen"), False)}
    if len(split_idx(rows, "ck", "test")):
        res = {"ck_test": evaluate(heads, policies, rows, feats, split_idx(rows, "ck", "test"), True), **res}
    d, f = res["devemo_test"], res["fer_private_seen"]
    dev_f1 = d["candidate"]["raw"]["macro_f1"] >= d["reliable"]["raw"]["macro_f1"]
    cs, rs = d["candidate"]["selective"], d["reliable"]["selective"]
    dev_sel = (cs["precision_among_answers"] or 0) >= (rs["precision_among_answers"] or 0) - 0.02 and cs["coverage"] >= rs["coverage"]
    fer = f["candidate"]["raw"]["macro_f1"] >= f["reliable"]["raw"]["macro_f1"] - 0.02
    gate_version = PRE["release_gate"].get("gate_version", 1)
    if gate_version == 1:
        gate = {"G1_devemo_macro_f1": dev_f1, "G2_devemo_selective": dev_sel, "G3_fer_private_macro_f1": fer}
    elif gate_version == 3:
        rv = res["ravdess_test"]
        c, r = rv["candidate"]["raw"], rv["reliable"]["raw"]
        rv_raw = c["macro_f1"] >= r["macro_f1"] and c["negative_recall_mean"] >= r["negative_recall_mean"]
        cs3, rs3 = rv["candidate"]["selective"], rv["reliable"]["selective"]
        rv_sel = ((cs3["precision_among_answers"] or 0) >= (rs3["precision_among_answers"] or 0) - 0.02
                  and cs3["coverage"] >= rs3["coverage"])
        gate = {"G1_ravdess_macro_f1_and_negative_recall": rv_raw, "G2_ravdess_selective": rv_sel,
                "G3_devemo_macro_f1_seen": dev_f1, "G4_fer_private_macro_f1": fer}
    else:
        c, r = res["ck_test"]["candidate"]["raw"], res["ck_test"]["reliable"]["raw"]
        ck = c["macro_f1"] >= r["macro_f1"] and c["negative_recall_mean"] >= r["negative_recall_mean"]
        gate = {"G1_ck_macro_f1_and_negative_recall": ck, "G2_devemo_macro_f1_seen": dev_f1,
                "G3_devemo_selective_seen": dev_sel, "G4_fer_private_macro_f1": fer}
    res["release_gate"] = {**gate, "passed": all(gate.values()), "rule": PRE["release_gate"]}
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    summary = {k: {m: {"macro_f1": v["raw"]["macro_f1"], "acc": v["raw"]["accuracy"],
                       "neg_recall": v["raw"]["negative_recall_mean"],
                       "sel_prec": v["selective"]["precision_among_answers"], "coverage": v["selective"]["coverage"],
                       **({"clip_macro_f1": v["clip_raw"]["macro_f1"]} if "clip_raw" in v else {})}
                   for m, v in res[k].items()} for k in res if k != "release_gate"}
    print(json.dumps(summary, indent=1), "\nGATE:", json.dumps(res["release_gate"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["features", "train", "test"])
    p.add_argument("--dataset", default="finetune_v1", help="версия датасета: datasets/<dataset>, reports/<dataset>")
    p.add_argument("--experiment", default=None, help="протокол reports/<experiment> поверх того же датасета (напр. finetune_v3_1)")
    a = p.parse_args()
    configure(a.dataset, a.experiment)
    {"features": cmd_features, "train": cmd_train, "test": cmd_test}[a.command]()
