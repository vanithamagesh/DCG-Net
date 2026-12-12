import json
from pathlib import Path

O = Path("results/rvd/medIA")
J = lambda n: json.load(open(O / f"{n}.json")) if (O / f"{n}.json").exists() else None
f3 = lambda x: "" if x is None else f"{x:.3f}"
f4 = lambda x: "" if x is None else f"{x:.4f}"
ci = lambda c: f"{c[0]:.4f} to {c[1]:.4f}"
pct = lambda x: "" if x is None else f"{100 * x:.2f}%"
pv = lambda p: "" if p is None else ("< 1e-4" if p < 1e-4 else f"{p:.4f}")


def paired_rows(P, keys, fmt=f4):
    out = ["| Comparison | Mean A | Mean B | A − B | 95% CI (proxy-patient clustered) | 95% CI (video) | A better | Wilcoxon p |", "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        v = P[k]
        out.append(f"| {k} | {fmt(v['mean_a'])} | {fmt(v['mean_b'])} | {fmt(v['mean_difference'])} | {ci(v['ci95_patient_clustered'])} | {ci(v['ci95_video'])} | {v['a_better_fraction']:.2f} | {pv(v['wilcoxon_p'])} |")
    return out


L = []
a2 = J("A2_rerun_with_safeguard")
if a2:
    L += ["", "## A2. Video experiments rerun with the safeguard", ""]
    L += ["| Split | Videos | Errors | Videos with rejected steps | Rejected steps | Mean seconds per video (all methods) |", "|---|---|---|---|---|---|"]
    for s in ("validation", "testing", "training"):
        if s in a2:
            e = a2[s]
            L.append(f"| {s} | {e['videos']} | {len(e['errors'])} | {e['videos_with_rejected_refinement_steps']} | {e.get('rejected_refinement_steps', '')} | {e['seconds_per_video_mean']:.0f} |")
    t = a2["testing"]
    L += ["", "Test videos, means (new run; committed run in brackets):", "", "| Map | Label-transfer AP | Label-transfer Dice | Keyframe Dice | Keyframe ECE |", "|---|---|---|---|---|"]
    for k, sk in (("single", "single"), ("pf", "fused"), ("ecc", "stabilized"), ("none", None)):
        seg = (f"{t['segmentation_dice'][sk]:.4f} ({t['segmentation_dice_old'][sk]:.4f})", f"{t['segmentation_ece'][sk]:.4f} ({t['segmentation_ece_old'][sk]:.4f})") if sk else ("", "")
        L.append(f"| {k} | {t['transfer_ap'][k]:.4f} ({t['transfer_ap_old'][k]:.4f}) | {t['transfer_dice'][k]:.4f} ({t['transfer_dice_old'][k]:.4f}) | {seg[0]} | {seg[1]} |")
    L += ["", "Keyframe rows: single = single frame, pf = particle-filter fusion, ecc = stabilise-then-fuse."]
    td = J("A2_thread_count_differences")
    if td:
        x = td["testing"]
        L += ["", f"Reproducibility. The committed runs used four CPU threads, this run one. The network output then differs by up to 1.8e-7, and the particle filter amplifies this: in {x['over_1px']} of 118 test videos at least one frame's transform moved by more than 1 px (median of the per-video maximum {x['median_of_per_video_max_px']:.2f} px), in {x['over_5px']} by more than 5 px. The aggregate metrics above are unchanged to the third decimal. The largest differences are in the videos where the safeguard fired (isolated below)."]
    iso = O / "A2_safeguard_isolation.jsonl"
    if iso.exists():
        L += ["", "Safeguard isolated (same predictions, same thread count, safeguard on and off):", "", "| Video | Split | Rejected steps | Max |rotation| on / off (rad) | Max |log-scale| on / off | Transfer AP on / off | Fused keyframe Dice on / off |", "|---|---|---|---|---|---|---|"]
        for r in map(json.loads, open(iso)):
            on, off = r.get("with_safeguard", {}), r.get("without_safeguard", {})
            if "error" in off:
                L.append(f"| {r['video']} | {r['split']} | {on.get('rejected_steps')} | {f3(on.get('max_abs_rotation'))} / run failed | {f3(on.get('max_abs_log_scale'))} / run failed | not comparable | {f3(on.get('fused_keyframe', {}).get('dice'))} / run failed ({off['error'][:60]}) |")
                continue
            g = lambda d, a, b: d.get(a, {}).get(b)
            L.append(f"| {r['video']} | {r['split']} | {on.get('rejected_steps')} | {f3(on.get('max_abs_rotation'))} / {f3(off.get('max_abs_rotation'))} | {f3(on.get('max_abs_log_scale'))} / {f3(off.get('max_abs_log_scale'))} | {f3(g(on, 'transfer', 'ap'))} / {f3(g(off, 'transfer', 'ap'))} | {f3(g(on, 'fused_keyframe', 'dice'))} / {f3(g(off, 'fused_keyframe', 'dice'))} |")
    L += ["", "Files: `A2_rerun_with_safeguard.json`, `A2_per_video.csv`, `A2_thread_count_differences.json`, `A2_safeguard_isolation.jsonl`, raw rows in `raw/`."]
a4 = J("A4_patients_and_clustered_ci")
if a4:
    c = a4["counts"]
    L += ["", "## A4. Patients and patient-clustered confidence intervals", "",
          "The released RVD labels contain no patient identifier; the dataset record gives only the total (415 patients, 264 male, 151 female). Exact patient counts per split cannot be derived. As an approximation we group videos into proxy patients: maximal runs of video identifiers at most 5 apart with the same clinic, sex, diagnosis, device and split. This gives "
          f"{a4['proxy_total']} groups in total (more than the true 415, so the grouping under-merges and the clustered intervals are, if anything, too narrow): training {c['training']['proxy_patients']} groups for {c['training']['videos']} videos, validation {c['validation']['proxy_patients']} for {c['validation']['videos']}, test {c['testing']['proxy_patients']} for {c['testing']['videos']}.", ""]
    L += paired_rows(a4["comparisons"], list(a4["comparisons"]))
    L += ["", "SVP AUROC on the test videos (committed series):", "", "| Score | AUROC | 95% CI clustered | 95% CI video |", "|---|---|---|---|"]
    for k, v in a4["svp_auroc_presafeguard"].items():
        L.append(f"| {k} | {v['auroc']:.4f} | {ci(v['ci95_patient_clustered'])} | {ci(v['ci95_video'])} |")
    L += ["", f"Run time: {a4['run_time_seconds']:.0f} s. Files: `A4_patients_and_clustered_ci.json`, `A4_per_video.csv` (proxy group of every video)."]


def transfer_section(name, title, note):
    d = J(name)
    if not d:
        return []
    out = ["", f"## {title}", "", note, "", "| Method | Transfer AP | Transfer Dice | clDice | Frames without a transform | Gate-rejected frames | Median frame-to-frame step (px) |", "|---|---|---|---|---|---|---|"]
    for k, m in d["methods"].items():
        out.append(f"| {k} | {m['ap']:.4f} | {m['dice']:.4f} | {m['cldice']:.4f} | {pct(m['failure_fraction'])} | {pct(m.get('gate_rejected_fraction'))} | {f3(m['median_step_px'])} |")
    if d["methods"].get("ecc", {}).get("not_converged_fraction") is not None:
        out += ["", f"ECC did not converge on {pct(d['methods']['ecc']['not_converged_fraction'])} of frames; it then keeps the previous estimate, so these frames still have a transform."]
    out += ["", "Paired against the particle filter (A = particle filter):", ""] + paired_rows(d["paired_vs_pf"], list(d["paired_vs_pf"]))
    s = d["seconds_per_video"]
    out += ["", "Mean seconds per video: " + ", ".join(f"{k} {v:.1f}" for k, v in s.items()) + f" (one CPU thread). Files: `{name}.json`, `{name}_per_video.csv`."]
    return out


L += transfer_section("A5_vessel_icp", "A5. Vessel ICP baseline on real video", "Same centreline extraction and similarity ICP (Umeyama, with the A1 safeguard), fixed reference = centrelines of the keyframe prediction, each frame started from the previous frame's estimate, capture radius annealed from 24 to 2 px over 8 iterations, no particles. Label transfer as in the paper; region = intersection of the covered regions of all methods of B3 (118 test videos).")
L += transfer_section("B2_uniform_point_weights", "B2. Registration without uncertainty weights", "Particle filter with every centreline point weighted 1 (`var=None` in `frame_points`), nothing else changed; same predictions, same region as B3.")
L += transfer_section("B3_keypoint_baselines", "B3. Keypoint baselines on real video", "SIFT on the CLAHE-enhanced green channel inside the field of view, ratio test 0.8, similarity by `estimateAffinePartial2D` (RANSAC, 3 px). SuperRetina was not run: its released weights are only on Google Drive, which this session's network does not allow. All methods fused the same way and scored on one common region.")
a6 = J("A6_gate_rejection_sensitivity")
if a6:
    L += ["", "## A6. Gate-rejection sensitivity of the SVP score", "", "Per-frame fusion flags are saved in `raw/series/<split>/<video>.npz` (`fused`). The SVP scores were recomputed with the widths of gate-rejected frames treated as missing (left out of the Lomb-Scargle periodogram, not interpolated), the threshold again chosen on the validation videos. Same (new) series for both columns.", "",
          "| Frame rate | Score | Validation AUROC | Test AUROC | 95% CI clustered | Threshold | Accuracy | Recall | Specificity | Precision |", "|---|---|---|---|---|---|---|---|---|---|"]
    for fps in ("fps_file", "fps_25.0"):
        for k in ("max_all", "max_gated", "adjusted_all", "adjusted_gated"):
            e = a6[fps][k]; op = e["operating_point"]
            L.append(f"| {fps[4:]} | {k} | {e['validation']['auroc']:.3f} | {e['test']['auroc']:.3f} | {ci(e['test']['ci95_patient_clustered'])} | {op['threshold']:.3f} | {100*op['accuracy']:.1f} | {100*op['recall']:.1f} | {100*op['specificity']:.1f} | {'' if op['precision'] is None else round(100 * op['precision'], 1)} |")
    L += ["", f"Test videos with at least one gate-rejected frame: {a6['fps_file']['test_videos_with_gate_rejections']} of 118. Run time {a6['run_time_seconds']:.0f} s. Files: `A6_gate_rejection_sensitivity.json`, `A6_per_video.csv`."]
b1 = J("B1_fusion_baselines_temperature")
if b1:
    L += ["", "## B1. Fusion baselines and temperature scaling (118 test videos)", "",
          f"Same particle-filter transforms and gate for every fused map. (a) current rule: quality × anchor × 1/(variance + 0.01); (b) uniform over frames passing the gate (no anchor); (c) quality weights with the keyframe anchor; (d) inverse variance only; (e) single keyframe prediction with one temperature fitted on the 64 validation keyframes (T = {b1['temperature_single']:.3f}); (f) the current fused map with a temperature fitted on the 32 validation videos (T = {b1['temperature_fused']:.3f}). Region: field of view covered by the fused map. ECE with 15 equal-width bins. Uncertainty AUC: temporal variance for fused maps, dropout variance for single-frame maps, errors at 0.36. Validation thresholds (best mean Dice): " + ", ".join(f"{k} {v:.2f}" for k, v in b1["validation_thresholds"].items()) + ".", "",
          "| Map | Dice 0.36 | Dice val. thr. | clDice | AP | ECE | Brier | Uncertainty AUC |", "|---|---|---|---|---|---|---|---|"]
    for k, m in b1["means"].items():
        L.append(f"| {k} | {m['dice_036']:.4f} | {m['dice_valthr']:.4f} | {m['cldice']:.4f} | {m['ap']:.4f} | {m['ece']:.4f} | {m['brier']:.4f} | {m['uncertainty_auc']:.4f} |")
    L += ["", "Paired against (a) (A = the other map, B = (a)):", ""] + paired_rows(b1["paired_vs_a"], list(b1["paired_vs_a"]))
    L += ["", f"Run time {b1['run_time_seconds']:.0f} s (analysis, including prediction of the 64 validation keyframes). Files: `B1_fusion_baselines_temperature.json`, `B1_per_video.csv`."]
sel = J("B5_case_selection")
if sel and (O / "cases" / "case_values.json").exists():
    L += ["", "## B5. Real-image case figure", "", "Cases chosen from the new label-transfer results (legacy region): " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sel.items() if k != "rule") + ". The particle filter lost to ECC in only two test videos. Figure: `cases/case_figure.png` and `.pdf`; values recomputed from the raw videos with one thread, next to the stored values:", "",
          "| Video | Case | AP pf recomputed / stored | AP ECC recomputed / stored | AP none recomputed / stored | AP single recomputed / stored | Dice pf recomputed / stored |", "|---|---|---|---|---|---|---|"]
    for r in json.load(open(O / "cases" / "case_values.json")):
        L.append(f"| {r['video']} | {r['case']} | {f4(r['ap_pf_recomputed'])} / {f4(r['ap_pf_stored'])} | {f4(r['ap_ecc_recomputed'])} / {f4(r['ap_ecc_stored'])} | {f4(r['ap_none_recomputed'])} / {f4(r['ap_none_stored'])} | {f4(r['ap_single_recomputed'])} / {f4(r['ap_single_stored'])} | {f4(r['dice_pf_recomputed'])} / {f4(r['dice_pf_stored'])} |")
    L += ["", "In video 0248 the single-frame prediction also scores AP 0.094: the annotated vessel tree does not match the vessels visible in the keyframe, which points to a mismatch between annotation and frame rather than a registration failure.", "", "All recomputed values equal the stored ones. Run time about 12 minutes for the four videos (one thread, alongside B4). Script: `scripts/media_case_figure.py`; archive `pulsevessel_cases_v1.0.zip`."]
b4 = J("B4_semisynthetic_registration")
if b4:
    L += ["", "## B4. Semi-synthetic registration test on real keyframes", "",
          "First annotated keyframe of each test video at 384 px; 40-frame clip warped by `sample_path` (standard: p_jump 0.05, jump scale 8; strong: 0.12, 14) with the simulator's per-frame degradations (`OpticsRanges`); frame 0 is the unwarped, undegraded keyframe. Network with three dropout passes on every frame; every method registers to frame 0; seeds identical across methods. Errors are corner errors against the known transform over frames 1 to 39; a frame without a transform counts as an infinite error. SuperRetina not run (weights not reachable).", ""]
    for r in ("standard", "strong"):
        if r not in b4:
            continue
        e = b4[r]
        L += [f"**{r.capitalize()} regime** ({e['videos']} clips).", "", "| Method | Pooled median (px) | Pooled 90th pct (px) | Within 2 px | Median after a jump (px) | Frames without transform | Mean per-clip median (px) | Fused-map AP |", "|---|---|---|---|---|---|---|---|"]
        for k, p in e["pooled"].items():
            L.append(f"| {k} | {p['median']:.2f} | {p['p90']:.2f} | {100*p['within_2px']:.1f}% | {f3(p['median_after_jump'])} | {100*p['failed']:.2f}% | {e['per_video_mean'][k]['median']:.2f} | {e['ap'].get(k, float('nan')):.4f} |")
        L += ["", f"Jump frames (true step above 8 px): {e['pooled']['pf']['jump_frames']}. Single keyframe AP {e['ap']['single']:.4f}.", ""] + paired_rows(e["paired_vs_pf"], list(e["paired_vs_pf"])) + [""]
    L += [f"Files: `B4_semisynthetic_registration.json`, `B4_per_video.csv`, raw rows in `B4_raw/`."]
head = open(O / "RESULTS_medIA.md").read().split("\n## A2.")[0].split("\n## A4.")[0].rstrip()
(O / "RESULTS_medIA.md").write_text(head + "\n" + "\n".join(L) + "\n")
print("ok")
