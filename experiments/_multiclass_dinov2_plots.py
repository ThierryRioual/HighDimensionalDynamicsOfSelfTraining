"""Plot paired multiclass DINOv2 runs with a consistent method and class order."""

from __future__ import annotations

from textwrap import fill

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from experiments.cifar_dinov2_multiclass import selection_boundary_units
from experiments.plotting import (
    _summarize_trajectories,
    experiment_plot_style,
    plot_trajectory_comparison,
)


_METHODS = (
    ("dinov2", "DINOv2 embedding ST", "tab:blue"),
    ("gaussian", "Fitted Gaussian ST", "tab:green"),
    ("reference", "Effective process", "tab:orange"),
)
_RATES = {
    "test_error": "Test error",
    "selection_rate": "Selected / all unlabeled",
    "selected_error_fraction": "Wrong and selected / all unlabeled",
    "pseudo_label_error": "Wrong / selected",
}


def _series(runs, method, field, population=None):
    selection_boundary_units(runs)
    arms = (run["arms"][method] for run in runs)
    series = (arm[field] if population is None else arm[population][field] for arm in arms)
    return np.stack(list(series))


def _times(runs):
    return np.arange(len(runs[0]["arms"]["dinov2"]["common"]["test_error"]))


def _class_label(name):
    return fill(name.replace("_", " ").capitalize(), width=22)


def _method_legend(fig, extra=()):
    handles = [Line2D([], [], color=color, label=label) for _, label, color in _METHODS]
    fig.legend(handles=[*handles, *extra], loc="outside lower center", frameon=False,
               ncol=len(handles) + len(extra))


def plot_common_trajectories(runs, class_names):
    """Generalize the binary six-panel comparison to a shared real holdout."""
    rates = list(_RATES)[:3]
    results = {"iterations": _times(runs)}
    for method, _, _ in _METHODS:
        intercept = _series(runs, method, "intercept")
        results[method] = {
            **{rate: _series(runs, method, rate, "common") for rate in rates},
            "intercept": np.sqrt(np.mean(intercept**2, axis=-1)),
            "signal_alignment": _series(runs, method, "signal_alignment").mean(axis=-1),
            "weight_norm": _series(runs, method, "weight_norm"),
        }
    geometry = {
        "intercept": "RMS logit intercept",
        "signal_alignment": "Mean class-head alignment",
        "weight_norm": "RMS contrast weight norm",
    }
    titles = {**{rate: _RATES[rate] for rate in rates}, **geometry}
    with experiment_plot_style():
        fig, axes = plot_trajectory_comparison(results, list(titles), _METHODS)
    for ax, (field, title) in zip(axes.flat, titles.items()):
        ax.set_title(title)
        if field in rates:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    return fig


def plot_class_trajectories(runs, class_names, *, include_geometry=False):
    """Show class-level rates and, optionally, the geometry of each logit head."""
    times = _times(runs)
    columns = [(f"class_{metric}", title, "common") for metric, title in _RATES.items()]
    if include_geometry:
        columns.extend((
            ("intercept", "Logit bias", None),
            ("signal_alignment", "Class-head alignment", None),
            ("class_weight_norm", "RMS logit weight norm", None),
        ))
    with experiment_plot_style():
        fig, axes = plt.subplots(len(class_names), len(columns),
                                 figsize=(22 if include_geometry else 15, 11),
                                 sharex=True, sharey="col", squeeze=False, layout="constrained")
    for column, (field, title, population) in enumerate(columns):
        for method, _, color in _METHODS:
            values = _series(runs, method, field, population)
            for c, ax in enumerate(axes[:, column]):
                low, median, high, mean = _summarize_trajectories(values[:, :, c])
                ax.plot(times, median, color=color, linestyle="-", linewidth=1.6)
                ax.plot(times, mean, color=color, linestyle=":", linewidth=1.6)
                ax.fill_between(times, low, high, color=color, alpha=0.15, linewidth=0)
        axes[0, column].set_title(title)
        axes[-1, column].set_xlabel("Iteration")
        if population == "common":
            axes[0, column].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for c, name in enumerate(class_names):
        axes[c, 0].set_ylabel(_class_label(name))
    _method_legend(fig, (
        Line2D([], [], color="0.35", linestyle="-", label="Median"),
        Line2D([], [], color="0.35", linestyle=":", label="Mean"),
    ))
    return fig


def plot_paired_differences(runs, class_names, *, population="native"):
    """Compare discrepancies within seed on native or common held-out data."""
    differences = (
        ("gaussian", "dinov2", "Fitted Gaussian ST − DINOv2 ST", "tab:green"),
        ("reference", "gaussian", "Effective process − Gaussian ST", "tab:orange"),
        ("reference", "dinov2", "Effective process − DINOv2 ST", "tab:purple"),
    )
    rates = list(_RATES)[:3]
    results = {"iterations": _times(runs)}
    methods = []
    for left, right, label, color in differences:
        key = f"{left}-{right}"
        methods.append((key, label, color))
        results[key] = {
            rate: 100 * (_series(runs, left, rate, population) - _series(runs, right, rate, population))
            for rate in rates
        }
    with experiment_plot_style():
        fig, axes = plot_trajectory_comparison(results, rates, methods)
    for ax, rate in zip(axes.flat, rates):
        ax.set_title(_RATES[rate])
        ax.axhline(0, color="0.35", linestyle="--", linewidth=0.8)
    axes.flat[0].set_ylabel("Difference (percentage points)")
    return fig


def _snapshots(runs, method, t):
    return [run["arms"][method]["snapshots"][t] for run in runs]


def _pool_coordinate(snapshots, field, coordinate):
    values, masses = [], []
    for snapshot in snapshots:
        sample = snapshot[field][:, coordinate]
        values.append(sample)
        if field == "scores":
            weights = snapshot["score_weights"]
            masses.append(weights / weights.sum())
        else:
            masses.append(np.full(sample.size, 1 / sample.size))
    return np.concatenate(values), np.concatenate(masses) / len(snapshots)


def _shared_bins(samples, include_zero=False):
    low = min(values.min() for values in samples if values.size)
    high = max(values.max() for values in samples if values.size)
    if include_zero:
        low, high = min(low, 0), max(high, 0)
    padding = 0.035 * (high - low) if high > low else 0.05
    left, right = low - padding, high + padding
    if include_zero:
        # Keep rejection and acceptance mass on their respective sides.
        width = (right - left) / 60
        return width * np.arange(np.floor(left / width), np.ceil(right / width) + 1)
    return np.linspace(left, right, 61)


def _histogram(ax, values, weights, bins, color, linestyle="-"):
    # The weights carry probability mass. Subsets of a class retain the mass
    # they had in that class's full distribution.
    mass, _ = np.histogram(values, bins=bins, weights=weights)
    ax.stairs(mass / np.diff(bins), bins, color=color, linestyle=linestyle, linewidth=1.3)


def plot_checkpoint_geometry(runs, class_names):
    """Plot each Helmert coordinate separately, with equal mass per seed."""
    selection_boundary_units(runs)
    times = runs[0]["checkpoints"]
    channels = len(class_names) - 1
    fields = (("scores", "Training score"), ("weights", "Weight coordinate"))
    n_rows = len(fields) * channels
    snapshots = {
        (method, t): _snapshots(runs, method, t)
        for t in times for method, _, _ in _METHODS
    }
    with experiment_plot_style():
        fig, axes = plt.subplots(n_rows, len(times), figsize=(3.25 * len(times), 1.65 * n_rows + 0.65),
                                 sharex="row", sharey="row", squeeze=False, layout="constrained")
    for field_index, (field, label) in enumerate(fields):
        for j in range(channels):
            row = axes[field_index * channels + j]
            samples = {key: _pool_coordinate(group, field, j) for key, group in snapshots.items()}
            bins = _shared_bins([values[weights > 0] for values, weights in samples.values()])
            for ax, t in zip(row, times):
                for method, _, color in _METHODS:
                    _histogram(ax, *samples[method, t], bins, color)
            row[0].set_ylabel(f"{label} {j + 1}")
    for ax, t in zip(axes[0], times):
        ax.set_title(f"Iteration {t}")
    fig.supylabel("Probability density")
    _method_legend(fig)
    return fig


def _boundary_samples(snapshots, class_id):
    offsets, masses, correct = [], [], []
    for snapshot in snapshots:
        rows = (snapshot["classes"] == class_id) & ~snapshot["labeled"].astype(bool)
        weights = snapshot["score_weights"][rows]
        if weights.sum() > 0:
            offsets.append(snapshot["boundary"][rows])
            masses.append(weights / weights.sum())
            correct.append(snapshot["winner"][rows] == class_id)
    return (np.concatenate(offsets), np.concatenate(masses) / len(offsets), np.concatenate(correct))


def plot_selection_boundaries(runs, class_names):
    """Compare cutoff-offset subdensities for correct and incorrect winners."""
    boundary_units = selection_boundary_units(runs)
    times = runs[0]["checkpoints"]
    with experiment_plot_style():
        fig, axes = plt.subplots(len(class_names), len(times), figsize=(3.3 * len(times), 11),
                                 sharex="row", sharey="row", squeeze=False, layout="constrained")
    for c, name in enumerate(class_names):
        samples = {
            (method, t): _boundary_samples(_snapshots(runs, method, t), c + 1)
            for t in times for method, _, _ in _METHODS
        }
        bins = _shared_bins([values[weights > 0] for values, weights, _ in samples.values()],
                            include_zero=True)
        for ax, t in zip(axes[c], times):
            for method, _, color in _METHODS:
                values, weights, correct = samples[method, t]
                for rows, style in ((correct, "-"), (~correct, "--")):
                    _histogram(ax, values[rows], weights[rows], bins, color, style)
            ax.axvline(0, color="0.35", linewidth=1)
            if c == 0:
                ax.set_title(f"Iteration {t}")
        axes[c, 0].set_ylabel(_class_label(name))
    xlabel = ("Winning softmax probability minus threshold" if boundary_units == "probability"
              else "Winning logit gap minus threshold")
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    fig.supylabel("Density within unlabeled true class")
    _method_legend(fig, (
        Line2D([], [], color="0.35", linestyle="-", label="Correct winner"),
        Line2D([], [], color="0.35", linestyle="--", label="Incorrect winner"),
    ))
    return fig


def _row_probabilities(counts):
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, totals, out=np.full_like(counts, np.nan, dtype=float), where=totals > 0)


def plot_confusion_and_rejection(runs, class_names):
    """Show class prediction and rejection probabilities, averaged equally by seed."""
    titles = ("Initial test confusion", "Terminal test confusion", "Terminal teacher and rejection")
    specs = (("common", "confusion", 0), ("common", "confusion", -1), ("native", "rejection", -1))
    size = len(class_names)
    ids = [str(i + 1) for i in range(size)]
    with experiment_plot_style():
        fig, axes = plt.subplots(len(_METHODS), len(specs), figsize=(10, 9),
                                 squeeze=False, layout="constrained")
    for row, (method, label, _) in enumerate(_METHODS):
        for column, (population, field, t) in enumerate(specs):
            ax = axes[row, column]
            values = _series(runs, method, field, population)[:, t]
            rates = np.nanmean(_row_probabilities(values), axis=0)
            image = ax.imshow(rates, vmin=0, vmax=1, cmap="Blues", aspect="auto")
            prediction = ["R", *ids] if field == "rejection" else ids
            ax.set(xticks=np.arange(len(prediction)), xticklabels=prediction,
                   yticks=np.arange(size), yticklabels=ids)
            for (i, j), value in np.ndenumerate(rates):
                if np.isfinite(value):
                    ax.text(j, i, f"{100 * value:.0f}", color="white" if value > 0.55 else "black",
                            fontsize=8, ha="center", va="center")
            if row == 0:
                ax.set_title(titles[column])
            if column == 0:
                ax.set_ylabel(label)
    fig.supxlabel("Predicted class (R = rejected)")
    fig.supylabel("True class")
    fig.colorbar(image, ax=axes, shrink=0.7, label="Share of true class",
                 format=PercentFormatter(xmax=1))
    return fig


def plot_margin_trajectories(runs, class_names):
    """Show empirical and model moments of all true-class versus rival margins."""
    size = len(class_names)
    times = _times(runs)
    colors = plt.colormaps["tab10"].colors[:size]
    with experiment_plot_style():
        fig, axes = plt.subplots(size, 2 * len(_METHODS), figsize=(16, 10),
                                 sharex=True, squeeze=False, layout="constrained")
    for m, (method, label, _) in enumerate(_METHODS):
        for j, (stat, title) in enumerate((("mean", "mean"), ("std", "SD"))):
            empirical = np.median(_series(runs, method, f"empirical_margin_{stat}"), axis=0)
            gaussian = np.median(_series(runs, method, f"model_margin_{stat}"), axis=0)
            for c in range(size):
                ax = axes[c, 2 * m + j]
                for rival, color in enumerate(colors):
                    if rival != c:
                        ax.plot(times, empirical[:, c, rival], color=color, linewidth=1.2)
                        ax.plot(times, gaussian[:, c, rival], color=color, linestyle="--", linewidth=1.2)
                if j == 0:
                    ax.axhline(0, color="0.5", linewidth=0.6, zorder=0)
                if c == 0:
                    ax.set_title(f"{label}\n{title}")
    for c, name in enumerate(class_names):
        axes[c, 0].set_ylabel(_class_label(name))
        # Use a common scale for each statistic across methods within a true class.
        for subset in (axes[c, ::2], axes[c, 1::2]):
            low, high = np.array([ax.get_ylim() for ax in subset]).T
            for ax in subset:
                ax.set_ylim(low.min(), high.max())
    for ax in axes[-1]:
        ax.set_xlabel("Iteration")
    handles = [Line2D([], [], color=color, label=f"Rival {i + 1}") for i, color in enumerate(colors)]
    handles.extend((
        Line2D([], [], color="0.35", label="Common CIFAR holdout"),
        Line2D([], [], color="0.35", linestyle="--", label="Fitted Gaussian moments"),
    ))
    fig.legend(handles=handles, loc="outside lower center", frameon=False, ncol=len(handles))
    return fig


def _normalized_trace(overlaps):
    traces = np.trace(overlaps, axis1=-2, axis2=-1)
    idx = np.arange(traces.shape[1])
    diagonal = np.maximum(traces[:, idx, idx, :], 0)
    denom = np.sqrt(diagonal[:, :, None, :] * diagonal[:, None, :, :])
    similarity = np.divide(traces, denom, out=np.full_like(traces, np.nan), where=denom > 0)
    return np.clip(similarity, -1, 1)


def plot_history_overlaps(runs, class_names):
    """Plot normalized traces of the class-specific cross-time overlap blocks."""
    times = runs[0]["checkpoints"]
    with experiment_plot_style():
        fig, axes = plt.subplots(len(_METHODS), len(class_names), figsize=(13, 7),
                                 sharex=True, sharey=True, squeeze=False, layout="constrained")
    for m, (method, label, _) in enumerate(_METHODS):
        overlaps = _normalized_trace(_series(runs, method, "overlaps"))
        similarity = np.nanmedian(overlaps, axis=0)
        for c, (name, ax) in enumerate(zip(class_names, axes[m])):
            image = ax.imshow(similarity[:, :, c], vmin=-1, vmax=1, cmap="RdBu_r", origin="lower")
            ax.set(xticks=np.arange(len(times)), xticklabels=times,
                   yticks=np.arange(len(times)), yticklabels=times)
            if m == 0:
                ax.set_title(_class_label(name), fontsize=9, wrap=True)
        axes[m, 0].set_ylabel(label)
    fig.supxlabel("Checkpoint")
    fig.supylabel("Checkpoint")
    fig.colorbar(image, ax=axes, shrink=0.7, label="Normalized covariance-weighted overlap")
    return fig


def plot_frozen_head_margin_cdfs(samples, groups, *, fine=False, radius=2.0):
    """Compare empirical CDFs with equal weight per seed and test image."""
    times = tuple(dict.fromkeys(sample[0] for sample in samples))
    with experiment_plot_style():
        fig, axes = plt.subplots(len(groups), len(times), squeeze=False, sharex=True, sharey=True,
                                 figsize=(3.0 * len(times), 1.65 * len(groups) + 0.9),
                                 layout="constrained")
    for row, (group, name) in enumerate(groups.items()):
        for col, t in enumerate(times):
            ax = axes[row, col]
            for field, color, label in ((3, "tab:blue", "Real CIFAR holdout"),
                                        (4, "tab:green", "Fitted Gaussian holdout")):
                values = np.sort(np.concatenate([
                    sample[field][sample[2 if fine else 1] == group].ravel()
                    for sample in samples if sample[0] == t
                ]))
                left, right = values.searchsorted([-radius, radius], side="right")
                x = np.r_[-radius, values[left:right], radius]
                y = np.r_[left, np.arange(left + 1, right + 1), right] / len(values)
                ax.step(x, y, where="post", color=color, label=label)
                at_zero = values.searchsorted(0, side="right") / len(values)
                ax.scatter(0, at_zero, color=color, s=10, zorder=3)
            ax.axvline(0, color="0.45", linewidth=0.8, linestyle=":")
            if row == 0:
                ax.set_title(f"Iteration {t}")
        axes[row, 0].set_ylabel(_class_label(name))
    axes[0, 0].set(xlim=(-radius, radius), ylim=(0, 1))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for ax in axes[-1]:
        ax.set_xlabel("True-class margin")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig
