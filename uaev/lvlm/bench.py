"""Real-label hallucination benchmark for edge VLMs ("POPE-CCTV").

Frames come from AAU RainSnow (real rain and snow at traffic intersections, human labels). Each
frame is masked to the clip's labelled region, so every road user the VLM can see is labelled and
"absent" really means absent. For each frame and condition (clean, synthetic rain/fog/low light/
noise on top of the real weather) we record:
  * the VLM caption and the objects it asserts            -> CHAIR (caption hallucination)
  * P(yes) for "Is there a <object>?" for 6 road classes   -> POPE-style hallucination rate
    and 4 objects that never occur on these roads (boat, train, airplane, horse)
  * the edge detector's boxes and image-quality cues       -> evidence for the checker

  python -m uaev.lvlm.bench run --models smolvlm-256m smolvlm-500m
  python -m uaev.lvlm.bench report
"""

from __future__ import annotations

import argparse
import json
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

import cv2
import numpy as np

from ..datasets import load_coco
from .claims import COCO_ID, IMPOSSIBLE, ROAD, VEHICLE_GROUP, asserted_objects
from .checker import EVIDENCE, FEATURES

DEPLOY = EVIDENCE  # shipped checker: evidence cues only (chosen on the 30-frame pilot, before the full run)

ROOT = Path(__file__).resolve().parents[2]
AAU = ROOT / "data" / "aau_rainsnow"
RAW = ROOT / "results" / "lvlm"
OUT = ROOT / "docs" / "uaev_results" / "lvlm"
CONDITIONS = [("clean", 0), ("rain", 1), ("rain", 3), ("rain", 5), ("fog", 3), ("low_light", 3), ("gaussian_noise", 3)]
ID2OBJ = {v: k for k, v in COCO_ID.items()}


@dataclass
class BenchFrame:
    key: str
    clip: str
    site: str
    image: np.ndarray        # BGR, outside-label region blacked out
    present: Set[str]        # road objects truly in the labelled region
    unjudgeable: Set[str]    # classes with ignore regions in the frame (absence can't be judged)
    path: str = ""           # source PNG (used to find the clip video for the evidence window)


def aau_frames(per_clip: int = 5, root: Path = AAU) -> List[BenchFrame]:
    ann = root / "aauRainSnow-rgb.json"
    if not ann.exists():
        return []
    seq = load_coco(str(root), str(ann), name="aau")[0]
    by_clip: Dict[str, list] = defaultdict(list)
    for fr in seq.frames:
        by_clip[Path(fr.image).parent.name].append(fr)
    out = []
    for clip, frs in sorted(by_clip.items()):
        frs.sort(key=lambda f: f.image)
        pick = np.linspace(0, len(frs) - 1, per_clip).round().astype(int) if per_clip < len(frs) else range(len(frs))
        mask_p = Path(frs[0].image).parent.parent / f"{clip}-mask.png"
        mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) if mask_p.exists() else None
        for i in sorted(set(int(k) for k in pick)):
            fr = frs[i]
            img = cv2.imread(fr.image)
            if img is None:
                continue
            m = None
            if mask is not None:
                m = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                img[~m] = 0

            def inside(b):
                if m is None:
                    return True
                cx = int(np.clip((b[0] + b[2]) / 2, 0, img.shape[1] - 1))
                cy = int(np.clip((b[1] + b[3]) / 2, 0, img.shape[0] - 1))
                return bool(m[cy, cx])

            present = {ID2OBJ[int(c)] for b, c in zip(fr.boxes, fr.classes) if int(c) in ID2OBJ and inside(b)}
            unj = {ID2OBJ[int(c)] for b, c in zip(fr.ign_boxes, fr.ign_classes) if int(c) in ID2OBJ and inside(b)}
            out.append(BenchFrame(key=Path(fr.image).stem, clip=clip, site=clip.split("-")[0], image=img,
                                  present=present, unjudgeable=unj - present, path=fr.image))
    return out


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------------------- run

def run(models: List[str], per_clip: int, device: Optional[str]) -> None:
    from ..degrade import apply_corruption
    from ..detector import YoloDetector
    from .checker import detector_evidence, quality_evidence
    from .vlm import EdgeVLM

    frames = aau_frames(per_clip)
    print(f"[bench] {len(frames)} AAU frames from {len({f.clip for f in frames})} clips", flush=True)
    det = YoloDetector(device=device)
    RAW.mkdir(parents=True, exist_ok=True)
    objs = list(ROAD) + list(IMPOSSIBLE)
    for name in models:
        path = RAW / f"{name}.jsonl"
        done = set()
        if path.exists():
            for line in path.open():
                r = json.loads(line)
                done.add((r["key"], r["clip"], r["cond"]))
        vlm = EdgeVLM(name, device=device)
        with path.open("a") as fh:
            for k, fr in enumerate(frames):
                for cname, sev in CONDITIONS:
                    cond = f"{cname}-{sev}" if sev else cname
                    if (fr.key, fr.clip, cond) in done:
                        continue
                    img = apply_corruption(fr.image, cname, sev, seed=_seed(fr.clip, fr.key, cond)) if sev else fr.image
                    if cname != "clean":
                        img[fr.image.sum(axis=2) == 0] = 0  # keep the unlabelled region blank
                    cap = vlm.caption(img)
                    probs = vlm.probe(img, objs)
                    dets = det(img)
                    q = quality_evidence(img)
                    rec = {"model": name, "key": fr.key, "clip": fr.clip, "site": fr.site, "cond": cond,
                           "present": sorted(fr.present), "unjudgeable": sorted(fr.unjudgeable),
                           "caption": cap.text, "caption_ms": round(cap.ms, 1), "probe_ms": round(vlm.last_ms["probe"], 1),
                           "p_yes": {o: round(p, 5) for o, p in probs.items()}, "quality": q,
                           "evidence": {o: detector_evidence(dets, o) for o in objs + ["vehicle"]},
                           "dets": [[d.cls, round(d.conf, 4)] for d in dets]}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                if k % 10 == 0:
                    print(f"[bench] {name}: {k + 1}/{len(frames)} frames", flush=True)
        del vlm


# ----------------------------------------------------------------------------- evidence window

WIN_PATH = RAW / "window_evidence.jsonl"
WIN_STRIDE = 3   # same as the live stream's default stride
WIN_LEN = 5      # same as uaev.lvlm.live.WINDOW


def window_pass(per_clip: int, device: Optional[str] = "cpu") -> None:
    """Detector-only pass: for every benchmark frame and condition, run YOLO on the previous
    WIN_LEN-1 frames of the clip video (stride WIN_STRIDE) with the same mask and corruption, and
    store the max-over-window evidence. This is exactly what the live checker sees."""
    from ..degrade import apply_corruption
    from ..detector import YoloDetector
    from ..real_eval import video_for_frame
    from .checker import detector_evidence

    frames = aau_frames(per_clip)
    det = YoloDetector(device=device)
    objs = list(ROAD) + list(IMPOSSIBLE) + ["vehicle"]
    done = set()
    if WIN_PATH.exists():
        done = {(r["clip"], r["key"], r["cond"]) for r in map(json.loads, WIN_PATH.open())}
    caps: Dict[str, cv2.VideoCapture] = {}
    with WIN_PATH.open("a") as fh:
        for k, fr in enumerate(frames):
            vf = video_for_frame(fr.path, -1)
            prev = []
            if vf:
                cap = caps.setdefault(vf[0], cv2.VideoCapture(vf[0]))
                for j in range(WIN_LEN - 1, 0, -1):
                    n = vf[1] - j * WIN_STRIDE
                    if n < 0:
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
                    ok, im = cap.read()
                    if ok:
                        if im.shape[:2] != fr.image.shape[:2]:
                            im = cv2.resize(im, (fr.image.shape[1], fr.image.shape[0]))
                        im[fr.image.sum(axis=2) == 0] = 0
                        prev.append((n, im))
            for cname, sev in CONDITIONS:
                cond = f"{cname}-{sev}" if sev else cname
                if (fr.clip, fr.key, cond) in done:
                    continue
                window = []
                for n, im in prev + [(None, fr.image)]:
                    img = apply_corruption(im, cname, sev, seed=_seed(fr.clip, fr.key, cond) if n is None else _seed(fr.clip, fr.key, cond, n)) \
                        if sev else im
                    if sev and cname != "clean":
                        img[fr.image.sum(axis=2) == 0] = 0
                    window.append(det(img))
                ev = {}
                for o in objs:
                    e = [detector_evidence(d, o) for d in window]
                    ev[o] = {key: max(x[key] for x in e) for key in e[0]}
                fh.write(json.dumps({"clip": fr.clip, "key": fr.key, "cond": cond, "frames": len(window),
                                     "evidence": ev}) + "\n")
                fh.flush()
            if k % 10 == 0:
                print(f"[window] {k + 1}/{len(frames)} frames ({len(prev)} previous frames found)", flush=True)


def _load_window() -> Dict[tuple, dict]:
    if not WIN_PATH.exists():
        return {}
    return {(r["clip"], r["key"], r["cond"]): r["evidence"] for r in map(json.loads, WIN_PATH.open())}


# ----------------------------------------------------------------------------- report

def _load(model: str) -> List[dict]:
    p = RAW / f"{model}.jsonl"
    return [json.loads(l) for l in p.open()] if p.exists() else []


def _truth(rec: dict, obj: str) -> Optional[int]:
    """1 present, 0 absent, None if it can't be judged."""
    if obj in IMPOSSIBLE:
        return 0
    if obj == "vehicle":
        return int(any(o in rec["present"] for o in VEHICLE_GROUP))
    if obj not in ROAD:
        return None
    if obj in rec["present"]:
        return 1
    return None if obj in rec["unjudgeable"] else 0


def claims_table(recs: List[dict], window: Optional[Dict[tuple, dict]] = None):
    """One row per object claimed present by the VLM: probe P(yes) >= 0.5 or a caption assertion.
    With `window`, detector evidence is the max over the live system's 5-frame window."""
    from .checker import FEATURES, claim_features

    rows = []
    for r in recs:
        ev_all = (window or {}).get((r["clip"], r["key"], r["cond"]), r["evidence"])
        cap_objs = asserted_objects(r["caption"])
        for obj in set(list(r["p_yes"]) + cap_objs):
            p = r["p_yes"].get(obj, max(r["p_yes"].get(o, 0) for o in VEHICLE_GROUP) if obj == "vehicle" else None)
            if p is None:
                continue
            src_probe, src_cap = p >= 0.5, obj in cap_objs
            if not (src_probe or src_cap):
                continue
            t = _truth(r, obj)
            if t is None:
                continue
            f = claim_features(p, ev_all.get(obj, ev_all["vehicle"]), r["quality"])
            rows.append({"x": [f[k] for k in FEATURES], "f": f, "present": t, "site": r["site"], "clip": r["clip"],
                         "cond": r["cond"], "obj": obj, "probe": src_probe, "caption": src_cap, "p_yes": p,
                         "det_max": f["det_max"]})
    return rows


def _auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def _boot(clips, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    u = sorted(set(clips))
    idx = defaultdict(list)
    for i, c in enumerate(clips):
        idx[c].append(i)
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[u[j]] for j in rng.integers(0, len(u), len(u))])
        vals.append(fn(take))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def evaluate_model(model: str) -> dict:
    from .checker import ClaimVerifier

    recs = _load(model)
    if not recs:
        return {}
    res = {"model": model, "frames": len({(r["clip"], r["key"]) for r in recs}), "records": len(recs)}
    # ---- POPE-style probes
    pope = defaultdict(lambda: defaultdict(list))
    for r in recs:
        for obj, p in r["p_yes"].items():
            t = _truth(r, obj)
            if t is None:
                continue
            kind = "impossible" if obj in IMPOSSIBLE else "road"
            for cond in (r["cond"], "all"):
                pope[cond][(kind, t)].append(p >= 0.5)
    res["pope"] = {}
    for cond, d in pope.items():
        tp, fn_ = sum(d[("road", 1)]), len(d[("road", 1)]) - sum(d[("road", 1)])
        fp, tn = sum(d[("road", 0)]), len(d[("road", 0)]) - sum(d[("road", 0)])
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec_ = tp / (tp + fn_) if tp + fn_ else float("nan")
        res["pope"][cond] = {
            "hallucination_rate_road": fp / (fp + tn) if fp + tn else float("nan"),
            "hallucination_rate_impossible": float(np.mean(d[("impossible", 0)])) if d[("impossible", 0)] else float("nan"),
            "recall": rec_, "precision": prec,
            "f1": 2 * prec * rec_ / (prec + rec_) if prec + rec_ else float("nan"),
            "accuracy": (tp + tn) / (tp + tn + fp + fn_) if tp + tn + fp + fn_ else float("nan"),
            "yes_ratio": (tp + fp) / (tp + tn + fp + fn_) if tp + tn + fp + fn_ else float("nan"),
            "n_absent": fp + tn, "n_present": tp + fn_,
        }
    # ---- CHAIR on captions
    chair = defaultdict(lambda: {"mentions": 0, "halluc": 0, "caps": 0, "caps_halluc": 0, "caps_with_mention": 0})
    examples = []
    for r in recs:
        objs = [o for o in asserted_objects(r["caption"]) if _truth(r, o) is not None]
        bad = [o for o in objs if _truth(r, o) == 0]
        for cond in (r["cond"], "all"):
            c = chair[cond]
            c["caps"] += 1
            c["mentions"] += len(objs)
            c["halluc"] += len(bad)
            c["caps_with_mention"] += bool(objs)
            c["caps_halluc"] += bool(bad)
        if bad and len(examples) < 12:
            examples.append({"clip": r["clip"], "key": r["key"], "cond": r["cond"], "caption": r["caption"],
                             "hallucinated": bad, "present": r["present"]})
    res["chair"] = {k: {"CHAIR_i": v["halluc"] / v["mentions"] if v["mentions"] else float("nan"),
                        "CHAIR_s": v["caps_halluc"] / v["caps_with_mention"] if v["caps_with_mention"] else float("nan"),
                        **v} for k, v in chair.items()}
    res["caption_examples"] = examples
    res["latency_ms"] = {"caption_median": float(np.median([r["caption_ms"] for r in recs])),
                         "probe10_median": float(np.median([r["probe_ms"] for r in recs]))}
    # ---- checker, leave-one-intersection-out
    win = _load_window()
    have = sum((r["clip"], r["key"], r["cond"]) in win for r in recs)
    res["evidence_window"] = {"frames": WIN_LEN, "stride": WIN_STRIDE, "records_with_window": have,
                              "records": len(recs)}
    rows = claims_table(recs, win if have else None)
    rows_single = claims_table(recs)
    y = np.array([r["present"] for r in rows])
    sites = np.array([r["site"] for r in rows])
    clips = [r["clip"] for r in rows]

    def loio(feats, keep=0.95):
        X = np.array([[r["f"][k] for k in feats] for r in rows])
        score = np.zeros(len(rows))
        flag = np.zeros(len(rows), bool)
        for s in sorted(set(sites)):
            tr, te = sites != s, sites == s
            if y[tr].min() == y[tr].max():
                continue
            v = ClaimVerifier(features=list(feats)).fit(X[tr], y[tr], keep_true=keep)
            score[te] = v.score(X[te])
            flag[te] = score[te] < v.threshold
        return X, score, flag

    variants = {"checker (evidence + quality)": FEATURES, "checker (evidence only)": EVIDENCE,
                "VLM confidence only": ["vlm_logit"], "detector only": ["det_max", "det_count", "det_sum"]}
    var_res = {}
    for name, feats in variants.items():
        _, sc, fl = loio(feats)
        fc = y == 0
        var_res[name] = {"auroc": _auroc(y, sc), "false_claims_caught": float((fc & fl).sum() / max(fc.sum(), 1)),
                         "true_claims_flagged": float((~fc & fl).sum() / max((~fc).sum(), 1))}
    if have:  # same claims, evidence from the single benchmark frame only (no temporal window)
        saved = list(rows)
        rows[:] = rows_single
        _, sc1, fl1 = loio(DEPLOY)
        rows[:] = saved
        fc = y == 0
        var_res["checker, single-frame evidence"] = {
            "auroc": _auroc(y, sc1), "false_claims_caught": float((fc & fl1).sum() / max(fc.sum(), 1)),
            "true_claims_flagged": float((~fc & fl1).sum() / max((~fc).sum(), 1))}
    # operating points: the threshold is set on the training intersections to keep this share of true claims
    tradeoff = []
    for keep in (0.95, 0.90, 0.80, 0.70):
        _, _, fl = loio(DEPLOY, keep)
        fc = y == 0
        kept = ~fl
        tradeoff.append({"keep_true_target": keep,
                         "true_claims_kept": float((~fc & kept).sum() / max((~fc).sum(), 1)),
                         "false_claims_caught": float((fc & fl).sum() / max(fc.sum(), 1)),
                         "hallucination_share_before": float(fc.mean()),
                         "hallucination_share_after": float((fc & kept).sum() / max(kept.sum(), 1))})
    X, score, flag = loio(DEPLOY)
    false_claim = y == 0

    def summary(mask):
        m = np.asarray(mask)
        fc, tc = false_claim & m, (~false_claim) & m
        before = fc.sum() / m.sum() if m.sum() else float("nan")
        kept = m & ~flag
        after = (false_claim & kept).sum() / kept.sum() if kept.sum() else float("nan")
        return {"claims": int(m.sum()), "false_claims": int(fc.sum()),
                "hallucination_share_before": float(before), "hallucination_share_after": float(after),
                "false_claims_caught": float((fc & flag).sum() / fc.sum()) if fc.sum() else float("nan"),
                "true_claims_flagged": float((tc & flag).sum() / tc.sum()) if tc.sum() else float("nan")}

    allm = np.ones(len(rows), bool)
    # POPE after the checker: a 'yes' only counts if the checker accepts it
    probe = np.array([r["probe"] and r["obj"] in ROAD for r in rows])
    pa = res["pope"]["all"]
    fp_after = int((probe & false_claim & ~flag).sum())
    tp_before = int((probe & ~false_claim).sum())
    tp_after = int((probe & ~false_claim & ~flag).sum())
    res["pope_after_check"] = {
        "hallucination_rate_road_before": pa["hallucination_rate_road"],
        "hallucination_rate_road_after": fp_after / pa["n_absent"] if pa["n_absent"] else float("nan"),
        "recall_before": pa["recall"],
        "recall_after": pa["recall"] * tp_after / tp_before if tp_before else float("nan"),
    }
    res["checker"] = {
        "deployed_features": list(DEPLOY), "variants": var_res, "tradeoff": tradeoff,
        "auroc_checker": _auroc(y, score), "auroc_vlm_p_yes": var_res["VLM confidence only"]["auroc"],
        "auroc_detector": var_res["detector only"]["auroc"],
        "all": summary(allm),
        "probe_claims": summary(np.array([r["probe"] for r in rows])),
        "caption_claims": summary(np.array([r["caption"] for r in rows])),
        "by_condition": {c: summary(np.array([r["cond"] == c for r in rows])) for c in sorted({r["cond"] for r in rows})},
    }
    idx = np.arange(len(rows))
    res["checker"]["caught_ci95"] = _boot(clips, lambda t: (false_claim[t] & flag[t]).sum() / max(false_claim[t].sum(), 1))
    res["checker"]["share_after_ci95"] = _boot(
        clips, lambda t: (false_claim[t] & ~flag[t]).sum() / max((~flag[t]).sum(), 1))
    # deployable verifier for this model, trained on every claim
    v = ClaimVerifier(features=list(DEPLOY)).fit(X, y)
    v.save(ROOT / "uaev" / "assets" / f"claim_verifier_{model}.json")
    res["verifier_weights"] = dict(zip(v.features, np.round(v.coef, 3).tolist()))
    return res


def report(models: List[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    allres = {m: evaluate_model(m) for m in models}
    allres = {m: r for m, r in allres.items() if r}
    (OUT / "lvlm_results.json").write_text(json.dumps(allres, indent=1, default=float))
    pc = lambda v: "n/a" if v != v else f"{100 * v:.1f}%"
    L = ["# Edge VLM hallucination benchmark (AAU RainSnow, human labels)", "",
         "*Generated by `python -m uaev.lvlm.bench report`. Frames are masked to each clip's labelled region, so "
         "'absent' means absent. Conditions add synthetic degradations on top of the real rain/snow footage.*", ""]
    for m, r in allres.items():
        L += [f"## {m}", "", f"{r['frames']} frames × {len(CONDITIONS)} conditions. Median caption "
              f"{r['latency_ms']['caption_median']:.0f} ms, 10 probes {r['latency_ms']['probe10_median']:.0f} ms (dev GPU).", "",
              "### POPE-style probes and caption hallucination (CHAIR)", "",
              "| Condition | Halluc. rate (absent road obj.) | Halluc. rate (impossible obj.) | Recall | Yes-ratio | CHAIR_i | CHAIR_s |",
              "|---|---|---|---|---|---|---|"]
        for cond in ["all"] + [f"{c}-{s}" if s else c for c, s in CONDITIONS]:
            p, c = r["pope"].get(cond), r["chair"].get(cond)
            if p:
                L.append(f"| {cond} | {pc(p['hallucination_rate_road'])} | {pc(p['hallucination_rate_impossible'])} | "
                         f"{pc(p['recall'])} | {pc(p['yes_ratio'])} | {pc(c['CHAIR_i'])} | {pc(c['CHAIR_s'])} |")
        ck = r["checker"]
        L += ["", "### Grounded checker (leave-one-intersection-out)", "",
              f"AUROC for 'claimed object is really there': checker {ck['auroc_checker']:.3f}, VLM's own P(yes) "
              f"{ck['auroc_vlm_p_yes']:.3f}, detector alone {ck['auroc_detector']:.3f}.", "",
              "| Score | AUROC | False claims caught | True claims flagged |", "|---|---|---|---|"] + [
              f"| {k} | {v['auroc']:.3f} | {pc(v['false_claims_caught'])} | {pc(v['true_claims_flagged'])} |"
              for k, v in ck["variants"].items()] + ["",
              "Operating points (threshold fixed on the training intersections, deployed default 95%):", "",
              "| Target: keep true claims | True claims kept | False claims caught | Hallucinated share before → after |",
              "|---|---|---|---|"] + [
              f"| {100 * t['keep_true_target']:.0f}% | {pc(t['true_claims_kept'])} | {pc(t['false_claims_caught'])} | "
              f"{pc(t['hallucination_share_before'])} → {pc(t['hallucination_share_after'])} |" for t in ck["tradeoff"]] + ["",
              f"POPE with the checker: hallucination rate on absent road objects {pc(r['pope_after_check']['hallucination_rate_road_before'])} → "
              f"{pc(r['pope_after_check']['hallucination_rate_road_after'])}, recall {pc(r['pope_after_check']['recall_before'])} → "
              f"{pc(r['pope_after_check']['recall_after'])}.", "",
              "| Claims | n | Hallucinated before | Hallucinated after check | False claims caught | True claims flagged |",
              "|---|---|---|---|---|---|"]
        for lab, s in [("all", ck["all"]), ("probe 'yes' answers", ck["probe_claims"]), ("caption mentions", ck["caption_claims"])] + \
                [(f"cond: {k}", v) for k, v in ck["by_condition"].items()]:
            L.append(f"| {lab} | {s['claims']} | {pc(s['hallucination_share_before'])} | {pc(s['hallucination_share_after'])} | "
                     f"{pc(s['false_claims_caught'])} | {pc(s['true_claims_flagged'])} |")
        L += ["", f"95% CI (bootstrap over clips): false claims caught {pc(ck['caught_ci95'][0])}–{pc(ck['caught_ci95'][1])}; "
              f"hallucinated share after check {pc(ck['share_after_ci95'][0])}–{pc(ck['share_after_ci95'][1])}.", "",
              "Example hallucinated captions:", ""]
        for e in r["caption_examples"][:6]:
            L.append(f"- `{e['clip']}/{e['key']}` ({e['cond']}): “{e['caption']}” → hallucinated {e['hallucinated']}, "
                     f"really present {e['present']}")
        L.append("")
    (OUT / "LVLM_RESULTS.md").write_text("\n".join(L))
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--models", nargs="+", default=["smolvlm-256m", "smolvlm-500m"])
    r.add_argument("--per-clip", type=int, default=5)
    r.add_argument("--device", default=None)
    w = sp.add_parser("window")
    w.add_argument("--per-clip", type=int, default=5)
    w.add_argument("--device", default="cpu")
    p = sp.add_parser("report")
    p.add_argument("--models", nargs="+", default=["smolvlm-256m", "smolvlm-500m"])
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.models, a.per_clip, a.device)
    elif a.cmd == "window":
        window_pass(a.per_clip, a.device)
    else:
        report(a.models)


if __name__ == "__main__":
    main()
