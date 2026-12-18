"""Validate and summarize the six archived GenImage results with Python 3.9+."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SD = ("sdv4", "sdv5", "wukong")
OTHER = ("midjourney", "vqdm", "adm", "glide", "biggan")
ALL = SD + OTHER
NAMES = ("SD 1.4", "SD 1.5", "Wukong", "Midjourney", "VQDM", "ADM", "GLIDE", "BigGAN")
MAIN = ("repro", "fresh", "eta0", "ensemble")


def read(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_rows(rows, keys, metrics=("acc", "ap")):
    require(set(rows) == set(keys), "Unexpected generator set")
    for key, row in rows.items():
        require(row["n"] == (16000 if key == "sdv5" else 12000), f"Sample count for {key}")
        for metric in metrics:
            require(0 <= row[metric] <= 1, f"Invalid {metric} for {key}")


def check_mean(value, recorded, name):
    # The exported fractions and summaries have four decimal places.
    require(isclose(value, recorded, abs_tol=0.0001), f"{name}: {value} vs {recorded}")


def accuracy(rows, keys):
    return mean(rows[key]["acc"] for key in keys)


def summarize():
    tables = {}
    print("Run           n     macro   weighted       SD    other   macro AP")
    for run in MAIN:
        result = read(run)
        rows = tables[run] = result["per_generator"]
        check_rows(rows, ALL)
        n = sum(r["n"] for r in rows.values())
        weighted = sum(r["n"] * r["acc"] for r in rows.values()) / n
        macro, sd, other = (accuracy(rows, keys) for keys in (ALL, SD, OTHER))
        check_mean(macro, result["mean_acc"], run)
        if run in ("eta0", "ensemble"):
            summary = result["summary"]
            sd_key = "sd_family_mean_acc" if run == "ensemble" else "stable_diffusion_family_mean_acc"
            check_mean(sd, summary[sd_key], run)
            check_mean(other, summary["other_architectures_mean_acc"], run)
        ap = mean(r["ap"] for r in rows.values())
        print(f"{run:9} {n:6}   {macro:7.3%}   {weighted:7.3%}  {sd:7.3%}  {other:7.3%}    {ap:.4f}")

    print("\nGenerator      A (acc/AP)     B (acc/AP)     C (acc/AP)     C+ (acc/AP)")
    for key in ALL:
        require(tables["eta0"][key]["acc"] == tables["ensemble"][key]["sd14_only_acc"],
                f"Inconsistent SD 1.4 control for {key}")
        pairs = [f"{rows[key]['acc']:.2%}/{rows[key]['ap']:.4f}" for rows in tables.values()]
        print(f"{key:12} " + "  ".join(pairs))

    logo = read("logo")
    six = OTHER + ("wukong",)
    held_out = {g: row["held_out"] for g, row in logo["runs"].items()}
    check_rows(held_out, six)
    for key, row in logo["runs"].items():
        require(sorted(row["train_generators"]) == sorted(set(six) - {key}),
                f"Wrong training generators for {key}")
        require(row["train_size"] == 30000, f"LOGO training size for {key}")
    check_mean(accuracy(held_out, six), logo["mean_held_out_acc"], "LOGO")
    print(f"\nLOGO mean on unseen generators: {accuracy(held_out, six):.2%}")

    three = read("threeclass")
    check_rows(three["per_generator"], six, ("acc3", "binary_acc", "ap"))
    for key, row in three["per_generator"].items():
        require(row["scheme_c_binary_acc"] == tables["eta0"][key]["acc"],
                f"Inconsistent binary control for {key}")
    val = three["best_val_binary_acc"]
    require(0 <= val <= 1, "Invalid 3-class validation accuracy")
    print(f"3-class best binary validation (reported, not recomputed): {val:.2%}")
    print("3-class per-generator rows include training images.")
    return tables


def chart(tables):
    """Paired dot plot, identical linear scale for all eight generators."""
    ink, muted, blue, orange = "#132B43", "#45576B", "#005A9C", "#AC4100"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="490" viewBox="0 0 840 490">',
           '<title>GenImage accuracy with one or two Stable Diffusion inverters</title>',
           '<rect width="840" height="490" fill="#ffffff"/>',
           '<g font-family="Arial, sans-serif" font-size="18">']

    def label(x, y, text, color=ink, weight=400, anchor="start", size=18):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{text}</text>')

    def marker(x, y, paired):
        if paired:
            svg.append(f'<path d="M{x:.2f} {y-7}l7 7 -7 7 -7 -7z" fill="{orange}"/>')
        else:
            svg.append(f'<circle cx="{x:.2f}" cy="{y}" r="6" fill="{blue}"/>')

    def xpos(percent):
        return 187 + (percent - 30) * 7.4

    label(22, 36, "GenImage  /  Accuracy (%)", weight=700, size=23)
    for i, (title, color) in enumerate([("SD 1.4", blue), ("SD 1.4 + SD 1.5", orange)]):
        marker(487 + i * 139, 29, i)
        label(503 + i * 139, 36, title, color, 700)
    svg.append('<rect x="12" y="92" width="816" height="129" rx="5" fill="#EEF5FB"/>')
    for tick in range(30, 91, 10):
        x = xpos(tick)
        style = 'stroke="#65778A" stroke-dasharray="5 4" stroke-width="2"' if tick == 50 else 'stroke="#D2DDE7"'
        svg.append(f'<path d="M{x} 92V441" {style}/>')
        label(x, 79, tick, muted, 700 if tick == 50 else 400, "middle", 16)
    for i, (heading, color) in enumerate([("1 model", blue), ("2 models", orange)]):
        label(697 + 86*i, 79, heading, color, 700, "middle", 16)
    for index, (key, name) in enumerate(zip(ALL, NAMES)):
        y = 114 + 43*index + (4 if index >= 3 else 0)
        label(22, y+6, name, weight=700 if index < 3 else 400)
        for i, run in enumerate(("eta0", "ensemble")):
            acc = 100 * tables[run][key]["acc"]
            marker(xpos(acc), y - 5 + 10*i, i)
            label(697 + 86*i, y+6, f"{acc:.2f}", (blue, orange)[i], 700, "middle")
    label(22, 470, "Shaded rows: SD family      /      Dashed line: 50%      /      100,000 test images per run", muted, size=16)
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path, help="write the paired accuracy figure")
    args = parser.parse_args()
    tables = summarize()
    if args.svg:
        args.svg.write_text(chart(tables), encoding="utf-8")
