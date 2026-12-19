"""Exploratory data analysis of the development set (data/dev.csv) only.

The hold-out file is never read here. Writes reports/eda.json and PNG figures in
reports/figures/.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from goodware.data.schema import (  # noqa: E402
    BY_NAME,
    CLASS_NAMES,
    COLUMNS,
    FEATURE_COLUMNS,
    GROUP_KEY,
    LABEL,
    load_csv,
)
from goodware.data.source import DEV_CSV, FIGURES_DIR, REPORTS_DIR  # noqa: E402

COLORS = {0: "#257de0", 1: "#f47230"}  # goodware blue, malware orange
TEXT, MUTED = "#191919", "#666666"
DELPHI_STAMP = 708992537  # 1992-06-19 22:22:17, fixed value written by old Borland linkers


def r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def best_single_cutoff(values: np.ndarray, y: np.ndarray) -> dict:
    """Best accuracy of the rule 'predict class c when value >= t, the other class otherwise'."""
    order = np.argsort(values, kind="stable")
    v, yy = values[order], y[order]
    n = len(yy)
    # positives strictly below each candidate threshold (thresholds at distinct values)
    uniq, first = np.unique(v, return_index=True)
    pos_below = np.concatenate([[0], np.cumsum(yy)])[first]
    neg_below = first - pos_below
    total_pos = yy.sum()
    # rule A: malware when value >= t; rule B: malware when value < t
    acc_a = (neg_below + (total_pos - pos_below)) / n
    acc_b = (pos_below + ((n - total_pos) - neg_below)) / n
    ia, ib = int(np.argmax(acc_a)), int(np.argmax(acc_b))
    if acc_a[ia] >= acc_b[ib]:
        return {"threshold": uniq[ia], "malware_when": ">= threshold", "accuracy": r(acc_a[ia])}
    return {"threshold": uniq[ib], "malware_when": "< threshold", "accuracy": r(acc_b[ib])}


def column_profile(df: pd.DataFrame) -> dict:
    out = {}
    for c in COLUMNS:
        s = df[c.name]
        out[c.name] = {
            "kind": c.kind,
            "role": c.role,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "empty": int((s == "").sum()) if c.kind == "text" else 0,
            "unique": int(s.nunique()),
        }
    return out


def numeric_summary(df: pd.DataFrame) -> dict:
    out = {}
    for name in [c.name for c in COLUMNS if c.kind != "text" and c.role == "feature"]:
        s = df[name].astype("float64")
        q = s.quantile([0.01, 0.5, 0.99])
        out[name] = {
            "min": r(s.min(), 6),
            "p01": r(q[0.01], 6),
            "median": r(q[0.5], 6),
            "p99": r(q[0.99], 6),
            "max": r(s.max(), 6),
            "mean": r(s.mean(), 6),
            "std": r(s.std(), 6),
            "zeros": int((s == 0).sum()),
            "median_by_class": {
                CLASS_NAMES[k]: r(s[df[LABEL] == k].median(), 6) for k in CLASS_NAMES
            },
        }
    return out


def text_summary(df: pd.DataFrame) -> dict:
    out = {}
    for name in ("Identify", "ImportedDlls", "ImportedSymbols"):
        s = df[name]
        tokens = s.str.split().str.len()
        out[name] = {
            "empty": int((s == "").sum()),
            "unique": int(s.nunique()),
            "max_chars": int(s.str.len().max()),
            "median_chars": r(s.str.len().median(), 1),
            "median_tokens": r(tokens.median(), 1),
            "max_tokens": int(tokens.max()),
            "distinct_tokens": int(len(set(" ".join(s).split()))),
        }
    ident = df["Identify"].replace("", "(empty)")
    top = ident.value_counts().head(8)
    out["Identify"]["top_values"] = {k: int(v) for k, v in top.items()}
    out["Identify"]["empty_by_class"] = {
        CLASS_NAMES[k]: int(((df["Identify"] == "") & (df[LABEL] == k)).sum()) for k in CLASS_NAMES
    }
    return out


def duplicate_analysis(df: pd.DataFrame) -> dict:
    sizes = df.groupby(GROUP_KEY).size()
    labels_per_group = df.groupby(GROUP_KEY)[LABEL].nunique()
    conflicting = labels_per_group[labels_per_group > 1].index
    feat = df[list(FEATURE_COLUMNS)]
    feat_dup = feat.duplicated(keep=False)
    feat_groups = df[feat_dup].groupby(list(FEATURE_COLUMNS))[LABEL].nunique()
    # Rows whose SHA1 repeats: how often does another row of the same hash share its label?
    multi = df[df[GROUP_KEY].map(sizes) > 1]
    agree = multi.groupby(GROUP_KEY)[LABEL].transform(lambda s: s.nunique() == 1)
    return {
        "distinct_sha1": int(len(sizes)),
        "sha1_groups_with_repeats": int((sizes > 1).sum()),
        "rows_in_repeated_groups": int(sizes[sizes > 1].sum()),
        "rows_repeating_an_earlier_sha1": int(len(df) - len(sizes)),
        "largest_group_size": int(sizes.max()),
        "groups_with_conflicting_labels": int(len(conflicting)),
        "rows_in_conflicting_groups": int(df[GROUP_KEY].isin(conflicting).sum()),
        "fully_identical_rows_beyond_first": int(df.duplicated().sum()),
        "identical_feature_rows_beyond_first": int(feat.duplicated().sum()),
        "identical_feature_groups_with_conflicting_labels": int((feat_groups > 1).sum()),
        "repeated_sha1_rows_whose_group_label_is_unanimous": r(agree.mean()),
        "handling": (
            "All rows are kept. SHA1 is the group key for the hold-out split and for "
            "cross-validation, so repeated hashes never straddle a train/validation boundary. "
            "Hashes with conflicting labels are kept and treated as label noise."
        ),
    }


def date_years(s: pd.Series) -> pd.Series:
    return s.str.slice(0, 4).astype(int)


def leakage(df: pd.DataFrame) -> dict:
    y = df[LABEL].to_numpy()
    years = date_years(df["FirstSeenDate"])
    year_by_class = pd.crosstab(years, df[LABEL])
    dates = pd.to_datetime(df["FirstSeenDate"], format="%Y-%m-%d")
    days = ((dates - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1)).to_numpy()
    cut = best_single_cutoff(days, y)
    cut["threshold"] = str(
        (pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(cut["threshold"]))).date()
    )
    mal = dates[y == 1]
    in_window = dates.between(mal.min(), mal.max()).to_numpy()
    window_acc = r(np.mean(np.where(in_window, 1, 0) == y))

    stamp = df["TimeDateStamp"].to_numpy()
    stamp_years = pd.Series(
        pd.to_datetime(np.clip(stamp, 0, 4102444800), unit="s").year, index=df.index
    )
    collected_end = pd.Timestamp("2020-01-01").timestamp()
    stamp_cut = best_single_cutoff(stamp.astype("float64"), y)
    stamp_cut["threshold"] = int(stamp_cut["threshold"])

    return {
        "FirstSeenDate": {
            "verdict": "leakage: excluded from the model",
            "reason": (
                "Records when the sample was collected, not a property of the file; the two "
                "classes were collected over different periods."
            ),
            "range_by_class": {
                CLASS_NAMES[k]: [
                    str(dates[y == k].min().date()),
                    str(dates[y == k].max().date()),
                ]
                for k in CLASS_NAMES
            },
            "rows_by_year": {
                str(year): {CLASS_NAMES[k]: int(row.get(k, 0)) for k in CLASS_NAMES}
                for year, row in year_by_class.iterrows()
            },
            "best_single_cutoff": cut,
            "accuracy_of_rule_malware_iff_inside_malware_date_range": window_acc,
            "majority_class_accuracy": r(max(y.mean(), 1 - y.mean())),
        },
        "SHA1": {
            "verdict": "identifier: not a feature; used as group key",
            "reason": (
                "A hash has no generalisable meaning, but rows sharing a hash share their label "
                "almost always, so a model (or a split) that saw the hash could memorise it."
            ),
            "rows_sharing_a_hash_with_another_row": int(df[GROUP_KEY].duplicated(keep=False).sum()),
        },
        "TimeDateStamp": {
            "verdict": "kept as a numeric feature (a property of the file, set by the linker)",
            "zero": int((stamp == 0).sum()),
            "fixed_1992_borland_value": int((stamp == DELPHI_STAMP).sum()),
            "after_2019": int((stamp >= collected_end).sum()),
            "after_2019_by_class": {
                CLASS_NAMES[k]: int(((stamp >= collected_end) & (y == k)).sum())
                for k in CLASS_NAMES
            },
            "median_year_by_class": {
                CLASS_NAMES[k]: int(stamp_years[y == k].median()) for k in CLASS_NAMES
            },
            "best_single_cutoff": stamp_cut,
            "note": (
                "Linker timestamps can be forged or fixed (0, the 1992 Borland value, future "
                "dates), so the feature is noisy; it is a file property, unlike FirstSeenDate."
            ),
        },
    }


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def legend(ax) -> None:
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)


def figures(df: pd.DataFrame) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 100})
    y = df[LABEL]
    written = []

    def save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / name, dpi=110)
        plt.close(fig)
        written.append(f"reports/figures/{name}")

    # 1. Class balance
    fig, ax = plt.subplots(figsize=(4.2, 3))
    counts = y.value_counts().sort_index()
    bars = ax.bar(
        [CLASS_NAMES[k] for k in counts.index],
        counts.to_numpy(),
        color=[COLORS[k] for k in counts.index],
        width=0.55,
    )
    for b, v in zip(bars, counts.to_numpy(), strict=True):
        ax.annotate(
            f"{v:,} ({v / len(y):.1%})",
            (b.get_x() + b.get_width() / 2, v),
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT,
            xytext=(0, 2),
            textcoords="offset points",
        )
    ax.set_ylabel("rows")
    ax.set_title("Class balance (development set)", fontsize=10, color=TEXT)
    style(ax)
    save(fig, "class_balance.png")

    # 2. Numeric distributions by class (log10(1 + x)), plus entropy on a linear scale
    cols = ["Size", "SizeOfCode", "SizeOfInitializedData", "SizeOfImage", "ImageBase", "Entropy"]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5))
    for ax, name in zip(axes.flat, cols, strict=True):
        vals = df[name].astype("float64")
        log = name != "Entropy"
        x = np.log10(1 + vals) if log else vals
        bins = np.linspace(x.min(), x.max(), 40)
        for k in CLASS_NAMES:
            ax.hist(
                x[y == k],
                bins=bins,
                histtype="step",
                linewidth=1.5,
                color=COLORS[k],
                label=CLASS_NAMES[k],
                density=True,
            )
        ax.set_xlabel(f"log10(1 + {name})" if log else name, fontsize=8)
        style(ax)
    axes.flat[0].set_ylabel("density")
    axes.flat[3].set_ylabel("density")
    legend(axes.flat[0])
    fig.suptitle("Numeric features by class (development set)", fontsize=10, color=TEXT)
    save(fig, "numeric_by_class.png")

    # 3. FirstSeenDate year by class
    years = date_years(df["FirstSeenDate"])
    ct = pd.crosstab(years, y).sort_index()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    xs = np.arange(len(ct))
    w = 0.4
    for i, k in enumerate(CLASS_NAMES):
        ax.bar(
            xs + (i - 0.5) * w, ct.get(k, 0), width=w - 0.04, color=COLORS[k], label=CLASS_NAMES[k]
        )
    ax.set_xticks(xs, [str(v) for v in ct.index], rotation=90, fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("rows (log scale)")
    ax.set_title(
        "FirstSeenDate year by class: collection period, excluded as leakage",
        fontsize=10,
        color=TEXT,
    )
    style(ax)
    legend(ax)
    save(fig, "first_seen_year_by_class.png")

    # 4. TimeDateStamp year by class
    stamp = df["TimeDateStamp"].to_numpy()
    yrs = pd.Series(pd.to_datetime(np.clip(stamp, 0, 4102444800), unit="s").year)
    yrs = yrs.clip(1990, 2025)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bins = np.arange(1989.5, 2026.5, 1)
    for k in CLASS_NAMES:
        ax.hist(
            yrs[y.to_numpy() == k],
            bins=bins,
            histtype="step",
            linewidth=1.5,
            color=COLORS[k],
            label=CLASS_NAMES[k],
        )
    ax.set_yscale("log")
    ax.set_xlabel("TimeDateStamp year (clipped to 1990-2025; 0 shown as 1990)")
    ax.set_ylabel("rows (log scale)")
    ax.set_title("PE linker timestamp year by class", fontsize=10, color=TEXT)
    style(ax)
    legend(ax)
    save(fig, "timedatestamp_year_by_class.png")
    return written


def main() -> None:
    df = load_csv(DEV_CSV)
    y = df[LABEL]
    counts = y.value_counts()
    constant = [c for c in df.columns if df[c].nunique() == 1]
    report = {
        "source": "data/dev.csv (development set only; the hold-out is not read)",
        "shape": {"rows": len(df), "columns": df.shape[1]},
        "class_balance": {
            CLASS_NAMES[k]: {"rows": int(counts[k]), "fraction": r(counts[k] / len(df))}
            for k in CLASS_NAMES
        },
        "missing_values": {
            "rule": (
                "Text cells are strings; an empty text cell is ''. Numeric cells may not be "
                "empty. The loader rejects anything else."
            ),
            "missing_total": int(df.isna().sum().sum()),
            "empty_text_cells": {
                c.name: int((df[c.name] == "").sum()) for c in COLUMNS if c.kind == "text"
            },
        },
        "columns": column_profile(df),
        "constant_columns": constant,
        "feature_roles": {
            "numeric_features": [c for c in FEATURE_COLUMNS if BY_NAME[c].kind != "text"],
            "text_features": [c for c in FEATURE_COLUMNS if BY_NAME[c].kind == "text"],
            "excluded": {
                "SHA1": "identifier / group key",
                "FirstSeenDate": "leakage",
                "Label": "target",
            },
        },
        "duplicates": duplicate_analysis(df),
        "numeric_summary": numeric_summary(df),
        "text_summary": text_summary(df),
        "leakage_candidates": leakage(df),
    }
    report["figures"] = figures(df)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "eda.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote reports/eda.json and {len(report['figures'])} figures")


if __name__ == "__main__":
    main()
