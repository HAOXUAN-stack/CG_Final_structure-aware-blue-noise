"""Collect actual experiment outputs into a JSON model for report generation."""
from pathlib import Path
import json
import platform
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def f(value, digits=3):
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def main():
    df = pd.read_csv(RES / "main_metrics.csv")
    uniform = pd.read_csv(RES / "uniform_metrics.csv")
    paired = pd.read_csv(RES / "paired_full_vs_bnot.csv").set_index("metric")
    image_method = pd.read_csv(RES / "image_method_summary.csv")
    methods = ["wcs", "bnot", "aniso", "entropy", "full", "fixed_edge"]
    labels = {"wcs": "WCS", "bnot": "BNOT-Raster", "aniso": "SAOT-A",
              "entropy": "SAOT-E", "full": "SAOT-Full", "fixed_edge": "SAOT-FixedEdge",
              "random": "Random"}
    metrics = [("capacity_rms_percent", "Capacity RMS (%)", 3),
               ("capacity_max_percent", "Capacity max (%)", 3),
               ("transport_per_mass", "Transport/mass", 3),
               ("normalized_min_distance", "Norm. min. distance", 3),
               ("alignment_error_degrees", "Alignment (deg)", 3),
               ("reconstruction_ssim", "SSIM", 3),
               ("runtime_seconds", "Runtime (s)", 3)]
    summary = []
    means = df.groupby("method")
    for method in methods:
        group = means.get_group(method)
        row = [labels[method]] + [f(group[key].mean(), d) for key, _, d in metrics]
        summary.append(row)

    per_image = []
    for image in sorted(df.image.unique()):
        b = image_method[(image_method.image == image) & (image_method.method == "bnot")].iloc[0]
        a = image_method[(image_method.image == image) & (image_method.method == "aniso")].iloc[0]
        fu = image_method[(image_method.image == image) & (image_method.method == "full")].iloc[0]
        per_image.append([image.replace("_", " ").title(), f(b.alignment_error_degrees, 2),
                          f(a.alignment_error_degrees, 2), f(fu.alignment_error_degrees, 2),
                          f(fu.alignment_error_degrees - b.alignment_error_degrees, 2),
                          f(100 * (fu.transport_per_mass / b.transport_per_mass - 1), 1)])

    uniform_rows = []
    for method in ["random", "wcs", "bnot"]:
        group = uniform[uniform.method == method]
        uniform_rows.append([labels[method], f(group.normalized_min_distance.mean()),
                             f(group.normalized_min_distance.std()), f(group.low_frequency_power_1_5.mean()),
                             f(group.spectral_anisotropy_8_24.mean()), f(group.runtime_seconds.mean(), 2)])

    sweep_tables = {"anisotropy": [], "entropy": []}
    if (RES / "sweep_metrics.csv").exists():
        sweep = pd.read_csv(RES / "sweep_metrics.csv")
        for sweep_type in sweep_tables:
            sub = sweep[sweep.sweep_type == sweep_type]
            for value, group in sub.groupby("parameter_value"):
                sweep_tables[sweep_type].append([f(value, 3), f(group.alignment_error_degrees.mean(), 2),
                                                 f(group.transport_per_mass.mean(), 3),
                                                 f(group.normalized_min_distance.mean(), 3),
                                                 f(group.reconstruction_ssim.mean(), 3)])

    p = lambda key, field: float(paired.loc[key, field])
    data = {
        "date": "20 November 2026",
        "n_main_runs": len(df),
        "n_uniform_runs": len(uniform),
        "n_sweep_runs": int(len(pd.read_csv(RES / "sweep_metrics.csv"))) if (RES / "sweep_metrics.csv").exists() else 0,
        "summary_headers": ["Method"] + [name for _, name, _ in metrics],
        "summary_rows": summary,
        "per_image_headers": ["Input", "BNOT align.", "SAOT-A align.", "Full align.", "Full − BNOT (deg)", "Transport change (%)"],
        "per_image_rows": per_image,
        "uniform_headers": ["Method", "Mean norm. dmin", "SD", "Low-freq. power", "Spectral CV", "Runtime (s)"],
        "uniform_rows": uniform_rows,
        "uniform_bnot_distance": f(uniform[uniform.method == "bnot"].normalized_min_distance.mean()),
        "uniform_bnot_low_frequency": f(uniform[uniform.method == "bnot"].low_frequency_power_1_5.mean(), 4),
        "uniform_random_low_frequency": f(uniform[uniform.method == "random"].low_frequency_power_1_5.mean(), 4),
        "uniform_bnot_capacity": f(uniform[uniform.method == "bnot"].capacity_rms_percent.mean()),
        "sweep_headers": ["Weight", "Alignment (deg)", "Transport/mass", "Norm. dmin", "SSIM"],
        "anisotropy_sweep_rows": sweep_tables["anisotropy"],
        "entropy_sweep_rows": sweep_tables["entropy"],
        "bnot_capacity": f(p("capacity_rms_percent", "bnot_mean")),
        "full_capacity": f(p("capacity_rms_percent", "full_mean")),
        "wcs_capacity": f(df[df.method == "wcs"].capacity_rms_percent.mean()),
        "bnot_alignment": f(p("alignment_error_degrees", "bnot_mean")),
        "full_alignment": f(p("alignment_error_degrees", "full_mean")),
        "alignment_delta": f(p("alignment_error_degrees", "paired_difference")),
        "alignment_relative": f(p("alignment_error_degrees", "relative_change_percent"), 2),
        "alignment_ci": f"[{f(p('alignment_error_degrees', 'ci95_low'))}, {f(p('alignment_error_degrees', 'ci95_high'))}]",
        "alignment_p": f(p("alignment_error_degrees", "paired_t_pvalue"), 4),
        "transport_relative": f(p("transport_per_mass", "relative_change_percent"), 2),
        "transport_p": f(p("transport_per_mass", "paired_t_pvalue"), 4),
        "distance_bnot": f(p("normalized_min_distance", "bnot_mean")),
        "distance_full": f(p("normalized_min_distance", "full_mean")),
        "distance_relative": f(p("normalized_min_distance", "relative_change_percent"), 2),
        "distance_p": f(p("normalized_min_distance", "paired_t_pvalue"), 4),
        "ssim_bnot": f(p("reconstruction_ssim", "bnot_mean")),
        "ssim_full": f(p("reconstruction_ssim", "full_mean")),
        "ssim_p": f(p("reconstruction_ssim", "paired_t_pvalue"), 4),
        "rmse_relative": f(p("reconstruction_rmse", "relative_change_percent"), 2),
        "rmse_p": f(p("reconstruction_rmse", "paired_t_pvalue"), 4),
        "runtime_bnot": f(p("runtime_seconds", "bnot_mean"), 2),
        "runtime_full": f(p("runtime_seconds", "full_mean"), 2),
        "improved_images": int(sum(float(row[4]) < 0 for row in per_image)),
        "python": platform.python_version(),
        "platform": "Linux container, 2 logical CPU cores",
    }
    with open(ROOT / "report_assets" / "report_data.json", "w") as out:
        json.dump(data, out, indent=2)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
