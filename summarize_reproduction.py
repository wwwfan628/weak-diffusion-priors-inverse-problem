from pathlib import Path
import itertools
import numpy as np
import pandas as pd

ROOT = Path("reproduction_results")
OUT = Path("reproduction_summary")
OUT.mkdir(exist_ok=True)

DATASETS = ["celeba", "bedroom", "church"]
METRICS = ["psnr", "lpips", "ssim"]

LABELS = {
    "celeba": "CelebA",
    "bedroom": "Bedroom",
    "church": "Church",
    "inpainting": "Inpainting",
    "super": "Super-Resolution",
    "nonlinear": "Nonlinear",
    "gaussian": "Gaussian",
}

VARIANTS = [
    "adam_variance",
    "adam_holdout",
    "adamsphere_variance",
    "adamsphere_holdout",
]

# ----------------------------------------
# 1. Load and validate all results
# ----------------------------------------

records = []

for method in ["ours", "dps", "dmplug", "ablation"]:
    files = sorted((ROOT / method).rglob("*_metrics.npz"))

    for path in files:
        parts = path.relative_to(ROOT).parts

        if method == "ablation":
            _, variant, prior, dataset, task, _, filename = parts
        else:
            _, prior, dataset, task, _, filename = parts
            variant = "default"

        prefix = "final_" if method == "dps" else "es_final_"

        row = {
            "method": method,
            "variant": variant,
            "prior": prior,
            "dataset": dataset,
            "task": task,
            "image": filename.replace("_metrics.npz", ""),
        }

        with np.load(path) as data:
            for metric in METRICS:
                key = prefix + metric
                value = float(data[key])

                if not np.isfinite(value):
                    raise ValueError(f"Invalid {key}: {path}")

                row[metric] = value

        records.append(row)

df = pd.DataFrame(records)

group_cols = [
    "method", "variant", "prior", "dataset", "task"
]

assert len(df) == 4100, f"Expected 4100, got {len(df)}"

assert not df.duplicated(
    group_cols + ["image"]
).any(), "Duplicate results found"

# Expected experimental groups
expected = {}

for task, prior, dataset in itertools.product(
    ["inpainting", "super"], DATASETS, DATASETS
):
    expected[("ours", "default", prior, dataset, task)] = 100

for task, dataset in itertools.product(
    ["inpainting", "super"], DATASETS
):
    expected[("dps", "default", dataset, dataset, task)] = 100

for dataset in DATASETS:
    expected[("ours", "default", dataset, dataset, "nonlinear")] = 100

for task, dataset in itertools.product(
    ["inpainting", "nonlinear"], DATASETS
):
    expected[("dmplug", "default", dataset, dataset, task)] = 100

for variant, task, dataset in itertools.product(
    VARIANTS, ["inpainting", "gaussian"], ["bedroom", "church"]
):
    expected[("ablation", variant, dataset, dataset, task)] = 50

actual = df.groupby(group_cols).size().to_dict()

assert actual == expected, "Experimental group mismatch"

# Check that methods use the same image IDs
for (dataset, task), subset in df.groupby(["dataset", "task"]):
    image_sets = []

    for _, group in subset.groupby(["method", "variant", "prior"]):
        ids = set(group["image"])

        if len(ids) == 100:
            image_sets.append(ids)

    if image_sets:
        assert all(s == image_sets[0] for s in image_sets)

# Check ablation image IDs
for _, subset in df[df.method == "ablation"].groupby(
    ["dataset", "task"]
):
    image_sets = [
        set(g["image"])
        for _, g in subset.groupby("variant")
    ]
    assert all(s == image_sets[0] for s in image_sets)

df.to_csv(OUT / "all_metrics.csv", index=False)

print(f"Validated {len(df)} results in {len(actual)} groups.")

# ----------------------------------------
# 2. Compute group statistics
# ----------------------------------------

stats = df.groupby(group_cols)[METRICS].agg(
    ["mean", "std", "count"]
)

stats.columns = [
    f"{metric}_{stat}"
    for metric, stat in stats.columns
]

stats.to_csv(OUT / "group_statistics.csv")


def get_mean(method, prior, dataset, task, variant="default"):
    row = stats.loc[(method, variant, prior, dataset, task)]

    return {
        metric: float(row[f"{metric}_mean"])
        for metric in METRICS
    }


# ----------------------------------------
# 3. Table 3: Cross-domain performance
# ----------------------------------------

rows = []

for task in ["inpainting", "super"]:
    for method, prior in [
        ("dps", "in-domain"),
        ("ours", "celeba"),
        ("ours", "bedroom"),
        ("ours", "church"),
    ]:
        row = {
            "Task": LABELS[task],
            "Method": "DPS" if method == "dps" else "Ours",
            "Prior": LABELS.get(prior, prior),
        }

        for dataset in DATASETS:
            actual_prior = dataset if method == "dps" else prior

            values = get_mean(
                method, actual_prior, dataset, task
            )

            for metric in METRICS:
                row[f"{LABELS[dataset]}_{metric.upper()}"] = values[metric]

        rows.append(row)

table3 = pd.DataFrame(rows)

# ----------------------------------------
# 4. Table 4: Comparison with DMPlug
# ----------------------------------------

rows = []

for task in ["inpainting", "nonlinear"]:
    for dataset in ["celeba", "church", "bedroom"]:
        row = {
            "Task": LABELS[task],
            "Dataset": LABELS[dataset],
        }

        for method, name in [
            ("ours", "Ours"),
            ("dmplug", "DMPlug"),
        ]:
            values = get_mean(method, dataset, dataset, task)

            for metric in METRICS:
                row[f"{name}_{metric.upper()}"] = values[metric]

        rows.append(row)

table4 = pd.DataFrame(rows)

# ----------------------------------------
# 5. Table 5: Ablation study
# ----------------------------------------

rows = []

for task in ["gaussian", "inpainting"]:
    for dataset in ["church", "bedroom"]:
        row = {
            "Task": LABELS[task],
            "Dataset": LABELS[dataset],
        }

        for variant in VARIANTS:
            values = get_mean(
                "ablation", dataset, dataset, task, variant
            )
            row[variant] = values["psnr"]

        rows.append(row)

table5 = pd.DataFrame(rows)

# ----------------------------------------
# 6. Export and print tables
# ----------------------------------------

for name, table in [
    ("table3", table3),
    ("table4", table4),
    ("table5", table5),
]:
    table.to_csv(
        OUT / f"{name}_reproduced.csv",
        index=False
    )

    print("\n" + "=" * 100)
    print(name.upper())
    print("=" * 100)

    print(table.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    ))

print("\nAll results saved to:", OUT)
