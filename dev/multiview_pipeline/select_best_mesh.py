"""Geometry gate for candidate reconstructions (corrected coordinate frame)."""
from __future__ import annotations
import argparse, json
from pathlib import Path

GATE = {
    "min_mean_anchor_silhouette_iou": 0.90,
    "max_mean_anchor_depth_mae_norm": 0.05,
    "min_fscore_0.02": 0.75,
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparison-report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor-tag", default="A_front_single")
    ap.add_argument("--reference-mesh", default="output/Multiview/helmet/anchor/selected_anchor.glb")
    a = ap.parse_args()
    rep = json.load(open(a.comparison_report))
    decisions = {}
    for tag, m in rep["meshes"].items():
        if tag == a.anchor_tag:
            continue
        reasons = []
        if m["mean_anchor_silhouette_iou"] is None or m["mean_anchor_silhouette_iou"] < GATE["min_mean_anchor_silhouette_iou"]:
            reasons.append(f"mean_anchor_silhouette_iou {m['mean_anchor_silhouette_iou']} < {GATE['min_mean_anchor_silhouette_iou']}")
        if m["mean_anchor_depth_mae_norm"] is None or m["mean_anchor_depth_mae_norm"] > GATE["max_mean_anchor_depth_mae_norm"]:
            reasons.append(f"mean_anchor_depth_mae_norm {m['mean_anchor_depth_mae_norm']} > {GATE['max_mean_anchor_depth_mae_norm']}")
        key = f"{tag}_vs_{a.anchor_tag}"
        fs = rep["comparisons"].get(key, {}).get("fscore_0.02")
        if fs is None or fs < GATE["min_fscore_0.02"]:
            reasons.append(f"fscore_0.02 {fs} < {GATE['min_fscore_0.02']}")
        decisions[tag] = {
            "accepted": len(reasons) == 0, "reasons": reasons,
            "geometry_metrics": {
                "mean_anchor_silhouette_iou": m["mean_anchor_silhouette_iou"],
                "mean_anchor_depth_mae_norm": m["mean_anchor_depth_mae_norm"],
                "mean_anchor_normal_deg": m["mean_anchor_normal_deg"],
                "independent_front_ref_iou": m["independent_front_ref_aligned_iou"],
                "fscore_0.02": fs,
                "chamfer_symmetric": rep["comparisons"].get(key, {}).get("chamfer_symmetric"),
            },
        }
    accepted = [t for t, d in decisions.items() if d["accepted"]]
    # Rank accepted reconstructed meshes by geometry score (anchor IoU + F-score - depth error)
    def rank(t):
        m = decisions[t]["geometry_metrics"]
        return (m["mean_anchor_silhouette_iou"] or 0) + (m["fscore_0.02"] or 0) - (m["mean_anchor_depth_mae_norm"] or 0)
    selected = a.anchor_tag  # Preservation alone cannot justify promotion.
    out = {
        "gate": GATE,
        "anchor_reference": a.anchor_tag,
        "decisions": decisions,
        "accepted_reconstructions": accepted,
        "selected_reconstruction": selected,
        "best_preservation_candidate": max(accepted, key=rank) if accepted else None,
        "promotion_requires_independent_quality_review": True,
        "selected_glb": rep["meshes"].get(selected, {}).get("glb") if selected in rep["meshes"] else a.reference_mesh,
        "geometry_reference_glb": a.reference_mesh,
        "rule": "Corrected coordinate frame; accept a reconstructed mesh only if it matches the deterministic anchor in 10-view silhouette, depth, and surface F-score; rank accepted meshes by combined geometry score.",
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
