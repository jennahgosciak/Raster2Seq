"""Score the color-threshold baseline with Raster2Seq's own loader and metrics,
using the same rules as engine.py (engine.evaluate_floor) for OSM, so all the evaluation results are comparable.
  - ground truth from build_dataset (resize/pad to image size, seq_len truncation, as in training)
  - predicted polygons with the same minimum area filter (engine._keep_condition, engine.OSM_MIN_POLY_AREA; lines kept)
  - line metrics (line_*) from evaluations/line_eval.py, lines buffered --line_radius px
  - polygon metrics (room_*, corner_*, angles_*) on non-line shapes only
  - averages, F1, per-label results and 95% bootstrap intervals from engine.summarize; output in the
    same format as eval.py's results.txt

The color-threshold baseline itself is predict() from baselines/color_threshold.py in the
Vectorizing-Raster-Maps repo (unchanged). It runs on the original full-size crop, and its points are
mapped into the same resized/padded frame as the ground truth.

With --save_dir, also writes per-image outputs in eval.py's format, so the same tools work on the baseline:
  jsons/<id>.json (predicted shapes, as eval.py --save_pred), result_jsons/<id>.json (the image's scores),
  <id>_pred_floorplan_sem.png / <id>_gt_floorplan_sem.png (map-like label colors, as eval.py's plots)

Run from the root of the Raster2Seq folder, e.g.:
  python eval_baseline.py --dataset_root data-path --vrm_repo ../Vectorizing-Raster-Maps --per_label
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

from datasets import build_dataset, get_dataset_class_labels
from engine import LINE_BUFFER_PX, OSM_MIN_POLY_AREA, _keep_condition, _osm_results_specifications, summarize
from evaluations.line_eval import label_scores, line_scores
from evaluations.rplan_eval.Evaluator import Evaluator_RPlan
from util.eval_utils import compute_f1
from util.plot_utils import osm_label_colors, plot_semantic_rich_floorplan_opencv

LINE_NAMES = {"highway", "street", "railway", "path", "waterway", "runway", "unknown_line"}


def run_baseline(predict, file_name, name_to_id, image_size, skipped, gray=False, tol=12, join_px=12):
    """Color-threshold shapes for one crop, as (Nx2 points in the (e.g., 512px), category_id).
    predict() runs on the original crop; points get the same resize + centred pad as ResizeAndPad."""
    arr = np.array(Image.open(file_name).convert("RGB"))
    h, w = arr.shape[:2]
    scale = min(image_size / h, image_size / w)
    new_h, new_w = int(h * scale), int(w * scale)
    top, left = (image_size - new_h) // 2, (image_size - new_w) // 2
    out = []
    for s in predict(arr, tol=tol, join_px=join_px, gray=gray):
        cid = name_to_id.get(s["label"])
        if cid is None:  # label the dataset vocabulary doesn't have
            skipped[s["label"]] += 1
            continue
        pts = np.asarray(s["points"], dtype=float).reshape(-1, 2)
        pts = pts * [new_w / w, new_h / h] + [left, top]
        out.append((pts, cid))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--eval_set", default="test")
    p.add_argument("--image_size", type=int, default=256)  # as the model (eval.py)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--num_bins", type=int, default=32)
    p.add_argument("--vrm_repo", required=True, help="path to your Vectorizing-Raster-Maps folder")
    p.add_argument("--semantic_classes", type=int, default=None, help="default: number of labels + 1")
    p.add_argument("--per_label", action="store_true", help="also report precision / recall per label")
    p.add_argument("--num_images", type=int, default=-1)
    p.add_argument("--out", default="baseline_results.json")
    p.add_argument("--tol", type=int, default=12, help="color tolerance for matching colors")
    p.add_argument("--join_px", type=int, default=12, help="baseline: px gap between lines/polygons")
    p.add_argument("--gray", action="store_true", help="denotes grayscale data")
    p.add_argument("--save_dir", default=None, help="also save per-image predictions, scores and plots here")
    a = p.parse_args()

    sys.path.insert(0, os.path.abspath(a.vrm_repo))
    from baselines.color_threshold import predict  # noqa: E402

    # load annotations
    with open(os.path.join(a.dataset_root, "annotations", f"{a.eval_set}.json")) as f:
        cats = json.load(f)["categories"]
    name_to_id = {c["name"]: c["id"] for c in cats}
    if a.semantic_classes is None:
        a.semantic_classes = len(cats) + 1

    # Same flags build_dataset reads from main_ddp.py / eval.py.
    args = argparse.Namespace(
        # osm dataset: what Jennah trains with
        dataset_root=a.dataset_root, dataset_name="osm", image_size=a.image_size,
        seq_len=a.seq_len, num_bins=a.num_bins, semantic_classes=a.semantic_classes,
        poly2seq=True, image_norm=False, wd_only=False, add_cls_token=False,
        per_token_sem_loss=True, converter_version="v3", disable_image_transform=True,
    )
    dataset = build_dataset(a.eval_set, args)
    evaluator = Evaluator_RPlan(disable_overlapping_filter=True, wd_as_line=False)

    # line labels and buffering, as in evaluate_floor
    anns = dataset.coco.dataset["annotations"]
    # get line classes
    line_classes = {x["category_id"] for x in anns if x.get("source_geom_type", x.get("geom_type")) == "line"}
    buffered = any("source_geom_type" in x for x in anns)
    print(f"{len(cats)} labels, line classes: {sorted(line_classes)}, buffered lines: {buffered}")

    size = a.image_size
    # all metrics from the evaluator
    metric_category = ["room", "corner", "angles", "room_sem", "all", "all_corner"]
    if a.save_dir:
        for sub in ("jsons", "result_jsons"):
            os.makedirs(os.path.join(a.save_dir, sub), exist_ok=True)
        id2name = get_dataset_class_labels("osm")[0]
        colors = osm_label_colors(id2name)
    scene_results, line_results, label_results, skipped = [], [], [], defaultdict(int)
    n_images = len(dataset) if a.num_images < 0 else min(a.num_images, len(dataset))
    for idx in range(n_images):
        rec = dataset[idx]
        inst = rec["instances"]
        gt = [(g[0].reshape(-1, 2).astype(np.int32), int(c))  # as evaluate_floor
              for g, c in zip(inst.gt_masks.polygons, inst.gt_classes.tolist())]
        # todo: make gt and preds rounding consistent
        # but matches eval.py
        preds = [(np.round(q).astype(np.int32), c) for q, c in run_baseline(predict, rec["file_name"], name_to_id, size, skipped, a.gray, a.tol, a.join_px)]

        # the same area filter on both sides, lines kept
        gt = [(q, c) for q, c in gt if _keep_condition(q, c, line_classes, OSM_MIN_POLY_AREA)]
        preds = [(q, c) for q, c in preds if _keep_condition(q, c, line_classes, OSM_MIN_POLY_AREA)]
        pq, pc = [q for q, _ in preds], [c for _, c in preds]
        gq, gc = [q for q, _ in gt], [c for _, c in gt]

        # lines: band half-width = the build-time buffer at this image's scale
        img = dataset.coco.imgs[rec["image_id"]]
        radius = LINE_BUFFER_PX * size / max(img["width"], img["height"])
        lr = line_scores(pq, pc, gq, gc, line_classes, (size, size), radius=radius, buffered=buffered)
        if lr:
            line_results.append(lr)
        if a.per_label:
            ls = label_scores(pq, pc, gq, gc, line_classes, (size, size), radius=radius, buffered=buffered)
            label_results.append(ls)

        # Polygons: everything that is not a line.
        pp = [(q, c) for q, c in preds if c not in line_classes]
        gp = [(q, c) for q, c in gt if c not in line_classes]
        r = evaluator.evaluate_scene(room_polys=[q for q, _ in pp], room_types=[c for _, c in pp],
                                     gt_polys=[q for q, _ in gp], gt_polys_types=[c for _, c in gp],
                                     img_size=(size, size))
        _osm_results_specifications(r, [q for q, _ in pp], [q for q, _ in gp], scores, True)
        scene_results.append({k: v for k, v in r.items() if np.isscalar(v)})

        if a.save_dir:  # per-image outputs, saved
            sid = str(rec["image_id"]).zfill(5)
            with open(os.path.join(a.save_dir, "jsons", f"{sid}.json"), "w") as f:
                json.dump([{"image_id": sid, "segmentation": q.astype(float).tolist(), "category_id": int(c), "id": k}
                           for k, (q, c) in enumerate(preds)], f)
            with open(os.path.join(a.save_dir, "result_jsons", f"{sid}.json"), "w") as f:
                json.dump(compute_f1(dict(scene_results[-1]), metric_category), f)
            for name, shapes in (("pred", preds), ("gt", gt)):
                # predicted and ground truth images?
                plot_semantic_rich_floorplan_opencv(
                    [[q, c, c in line_classes] for q, c in shapes],
                    os.path.join(a.save_dir, f"{rec['image_id']}_{name}_floorplan_sem.png"),
                    img_w=size, img_h=size, door_window_index=[], semantics_label_mapping=id2name,
                    plot_text=False, label_colors=colors)

        if (idx + 1) % 50 == 0:
            print(f"{idx + 1}/{n_images} images")

    if skipped:
        print(f"predicted labels not in the dataset (skipped): {dict(skipped)}")
    res, _ = summarize(scene_results, line_results, label_results, metric_category, "osm")
    res["num_images"] = n_images
    res["settings"] = vars(a)
    # output same format
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
