"""Export small, seed-free tables from local experiment outputs for GitHub."""
from pathlib import Path

import pandas as pd


RESULTS = Path(__file__).resolve().parents[3] / "results/bnn/poly_transfer"


def export(root=RESULTS):
    def read(name):
        return pd.read_csv(root / f"{name}.csv", low_memory=False)

    def write(name, frame):
        if "seed" in frame.columns or frame.empty:
            raise ValueError(f"Expected nonempty aggregate table: {name}")
        target = root / f"{name}.csv"
        tmp = target.with_suffix(".tmp")
        frame.to_csv(tmp, index=False, float_format="%.10g", lineterminator="\n")
        tmp.replace(target)
        print(name, len(frame))

    # Keep the paired analysis's original seed-level bootstrap and pooling.
    stats = ["median", "mean", "wins", "lo", "hi"]
    columns = ["study", "shape", "n", "contrast", "n_seeds", "n_pairs"]
    write("contrasts", read("paired_summary")[columns + ["population_r2_" + k for k in stats]])

    selection = read("selection")
    keys = ["study", "shape", "n", "method"]
    selected = selection.loc[selection.selected]
    if selected.duplicated(keys + ["seed"]).any() or len(selected) != len(selection.groupby(keys + ["seed"])):
        raise ValueError("Each fit must select one model")
    counts = selected.groupby(keys + ["candidate"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["0", "1", "2", "3", "4", "6", "joint"], fill_value=0)
    write("choice_counts", counts.add_prefix("chosen_").reset_index())

    costs = read("costs")
    fields = [k for k in costs if k.endswith("_s")] + ["steps"]
    grouped = costs.groupby(["study", "n", "method"])
    medians = grouped[fields].median()
    medians.insert(0, "count", grouped.size())
    medians["max_overrun_s"] = grouped.difference_s.max()
    write("cost_summary", medians.dropna(axis=1, how="all").reset_index())

    # d=0 already sums the included degrees for one true component per fit.
    components = read("components")
    mixed = components.loc[(components["shape"] == "mixed") & (components.d == 0)]
    grouped = mixed.groupby(["n", "method", "component", "kind"]).gain
    contributions = grouped.agg(["count", "mean", "median"])
    contributions["median_component_fraction"] = 8 * contributions["median"]
    write("mixed_summary", contributions.reset_index())

    oracle = read("oracle")
    metrics = ["direct", "B3_initial_check", "B3_initial_teacher_mse", "natural", "C2",
               "natural_teacher_mse", "C2_teacher_mse", "natural_minus_direct", "C2_minus_natural"]
    grouped = oracle.groupby(["shape", "n", "source", "method"])
    medians = grouped[metrics].median()
    medians.insert(0, "count", grouped.size())
    write("oracle_summary", medians.reset_index())


if __name__ == "__main__":
    export()
