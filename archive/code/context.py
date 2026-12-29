"""Select contextual checks from the final primary aggregation.

These frozen auxiliary analyses are reported separately from the count-based
reanalyses. No test-set threshold in matching.csv is a deployable rule.
"""

import argparse
import json
from pathlib import Path

from extract import BALANCED, BB, GLOBAL, save


def export(primary, out):
    v = json.loads((primary / "verified_metrics.json").read_bytes())
    assert str(v["schema_version"]) == "1.5"
    ev = v["event_matched_controls"]
    assert ev["backbone"] == "dinov2_vitb14" and ev["core_parity_max_abs_diff"] < 1e-6
    events = []
    for cat, rec in ev["per_category"].items():
        for bank, method in (("G", GLOBAL), ("B", BALANCED)):
            for seed, item in rec["methods"][method].items():
                for key in (
                    "pooled_pixel_empirical",
                    "cc_empirical",
                    "cc_conformal",
                    "pmax_conformal_raw",
                    "pmax_conformal_filt",
                    "cc_gaussian",
                ):
                    z = item["alphas"]["0.05"][key]
                    # In THIS file the first field is the pre-filter rate.
                    any_pix, cc25 = 100 * z["empirical_normal_far"], 100 * z["empirical_cc_review_far"]
                    assert cc25 <= any_pix + 1e-9
                    filtered = key.startswith("cc_") or key.endswith("_filt")
                    events.append(
                        dict(
                            cat=cat,
                            bank=bank,
                            seed=seed,
                            cal=item["n_cal"],
                            rule=key,
                            infinite=int(z["infinite_threshold"]),
                            any_pixel=any_pix,
                            cc25=cc25,
                            emitted=cc25 if filtered else any_pix,
                            iou=100 * z["cal_pixel_iou"],
                        )
                    )
    assert len(events) == 27 * 2 * 5 * 6
    save(out, "events", events)

    match = v["cc_event_counterfactuals"]
    assert match["seed"] == 42
    paired = []
    for cat, rec in match["per_category"].items():
        d = rec["tb_vs_patchcore_global_1nn"]
        paired.append(
            dict(
                cat=cat,
                finite=int(d["both_finite"]),
                G_far=100 * d["baseline_cc_test_far"],
                B_far=100 * d["method1_cc_test_far"],
                upper_far=100 * d["method1_matched_test_far"],
                exact_far=100 * d["method1_exact_matched_test_far"],
                original=100 * d["delta_cal_iou_total"],
                calibration=100 * d["delta_cc_cal_matched_iou"],
                upper=100 * d["delta_cc_test_matched_iou"],
                exact=100 * d["delta_cc_test_exact_matched_iou"],
            )
        )
    save(out, "matching", paired)

    shift = v["shift_commissioning_validation"]["prospective_3way_simulation"]
    assert shift["n_draws"] == 50
    policy, intervals = [], []
    for cat, r in shift["per_category"].items():
        for alpha, s in r["alphas"].items():
            for key in ("static_frozen", "prospective_triggered", "always_recalibrate"):
                p = s["policies_matched_eval_50draws"][key]
                policy.append(
                    dict(
                        cat=cat,
                        alpha=alpha,
                        policy=key,
                        sufficient=int(s["prop4_comm_finite_expected"]),
                        n_cal=r["n_cal_official"],
                        **r["split_sizes_3way"],
                        far=100 * p["mean_cc_far"],
                        iou=100 * p["mean_cal_pixel_iou"],
                        off=100 * p["abstention_rate"],
                    )
                )
    for ds, item in shift["scopes"].items():
        for alpha, s in item["alphas"].items():
            if alpha not in ("alpha_0.05", "alpha_0.10"):  # Duplicate aliases in v1.5
                continue
            dif = s["paired_differences_50draws"]["triggered_minus_static"]
            for scope in dif:
                for key in ("delta_cc_far", "delta_cal_pixel_iou"):
                    d = dif[scope][key]
                    lo, hi = d["ci95_nadeau_bengio"]
                    bl, bh = d.get("ci95_category_boot", (None, None))
                    intervals.append(
                        dict(
                            dataset=ds,
                            alpha=alpha.split("_")[-1],
                            scope=scope,
                            metric=key,
                            mean=100 * d["mean"],
                            corrected_lo=100 * lo,
                            corrected_hi=100 * hi,
                            category_lo=None if bl is None else 100 * bl,
                            category_hi=None if bh is None else 100 * bh,
                        )
                    )
    save(out, "shift", policy)
    save(out, "shift_intervals", intervals)

    # Original project-specific assessments, not a new registration.
    h, ab = v["h1_h5_adjudication"], v["ablations"]
    g = v["component_ablation_inference"]["A1_homogeneity_gate_3seed"]["overall_27"]
    q = ab["A2_quota_allocation"]["counterfactual_summary"][
        "stratcore_aggressive_75_25_vs_patchcore_global_1nn__cc_conformal"
    ]
    nc = v["negative_controls"][-1]
    assert nc["name"].startswith("NC4")
    entries = [
        ("H1_map_pp", 100 * q["delta_raw_map_iou"]),
        ("H1_threshold_pp", 100 * q["delta_tau_shift_iou"]),
        ("H1_small_median_pp", 100 * h["H1"]["clause_H1c_delta_tau_shift_rho_lt_1pct"]["median"]),
        ("H2_objects_median_pp", 100 * h["H2"]["clause_H2a_mvtec_objects_10_iou"]["delta_median"]),
        ("H2_nontexture_median_pp", 100 * h["H2"]["clause_H2a_all_non_texture_22_iou"]["delta_median"]),
        (
            "H3_restricted_checks",
            h["H3"]["clause_H3a_pooled_normal_exchangeable_validity"]["n_rows_checked"],
        ),
        (
            "H5_positive",
            h["H5"]["clause_H5a_four_backbone_families"]["n_families_strictly_positive_median"],
        ),
        ("NC4_fallback_pct", 100 * nc["unstratified_fallback_rate"]),
        ("A1_ties", g["ties"]),
        ("A1_delta_pp", 100 * g["delta_mean"]),
        ("A1_holm", g["adjusted_p_value"]),
    ]
    small = v["component_ablation_inference"]["A4b_factorial_5seed"]["tiny_defects_rho_lt_005"]
    for term, stat in small.items():
        assert stat["wins"] + stat["ties"] + stat["losses"] == 8
        entries.extend(
            [
                ("Small8_" + term + "_pp", 100 * stat["delta_mean"]),
                ("Small8_" + term + "_holm", stat["adjusted_p_value"]),
            ]
        )
    for cat in ("mvtec_ad/screw", "visa/pcb1"):
        run = ab["A7_stride_normalized_multiphase"]["runs"]["dinov2_vitb14__" + cat]
        for k in ("single_cc_iou", "fuse_cc_iou"):
            entries.append(("A7_" + cat.split("/")[1] + "_" + k, 100 * run[k]))
    for cat in ("grid", "leather"):
        mask = v["anomalydino_masking_audit"]["per_category"]["mvtec_ad/" + cat]
        for k in (
            "n_gt_pixels_224",
            "n_gt_patches_37",
            "patch_mask_zero_fraction",
            "patch_any_gt_overlap_zero_fraction",
            "pixel_post_interp_zero_fraction",
            "pixel_post_smooth_zero_fraction",
        ):
            entries.append(("mask_" + cat + "_" + k, mask[k]))
    save(out, "context", [dict(measure=k, value=x) for k, x in entries])
    perturb = []
    for name, pair in ab["A8_perturbation_robustness"]["runs"].items():
        bb, cat = name.split("__")
        for change in ("clean", "brightness_m015"):
            d = pair[change]
            perturb.append(
                dict(
                    bb=BB[bb],
                    cat=cat,
                    condition=change,
                    auc=100 * d["image_auroc"],
                    iou=100 * d["cc_cal_pixel_iou"],
                    far=100 * d["cc_empirical_normal_far"],
                )
            )
    save(out, "perturbation", perturb)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    export(args.primary, args.out)
