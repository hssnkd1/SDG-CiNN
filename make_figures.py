"""Build the manuscript's figures from the replayed benchmark data."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.ticker import LogFormatterMathtext

INK = "#172733"
MUTED = "#3f5262"
LINE = "#647887"
GRAY = "#e1e7ec"
BLUE = "#205c91"
TEAL = "#11665b"
ORANGE = "#a04811"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "semibold",
    "axes.labelcolor": INK,
    "axes.edgecolor": LINE,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=400, facecolor="white")
    fig.savefig(folder / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98], xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    return fig, ax


def box(ax, x, y, width, height, title, detail, color=BLUE, fill="#f2f7fc"):
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.075",
        facecolor=fill, edgecolor=color, linewidth=1.05, zorder=2,
    ))
    ax.text(x, y + 0.11, title, ha="center", va="center",
            fontsize=9.0, fontweight="semibold", color=INK, zorder=3)
    ax.text(x, y - 0.11, detail, ha="center", va="center",
            fontsize=8.25, color=MUTED, zorder=3)


def arrow(ax, start, end, color=LINE, dashed=False):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=9,
        linewidth=0.95, color=color,
        linestyle=(0, (3.5, 3)) if dashed else "-",
        shrinkA=0, shrinkB=0, zorder=1,
    ))


def line(ax, points, color=LINE, dashed=False):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=0.95, zorder=1,
            linestyle=(0, (3.5, 3)) if dashed else "-")


def architecture(folder):
    fig, ax = canvas(6.8, 2.58)
    y = 1.73
    box(ax, 0.67, y, 1.13, 0.64, "Coordinates", r"$\mathbf{x}$")
    ax.add_patch(FancyBboxPatch(
        (1.64, 0.98), 2.08, 1.44, boxstyle="round,pad=0.02,rounding_size=0.07",
        facecolor="#f2f7fc", edgecolor=BLUE, linewidth=1.05, zorder=2,
    ))
    ax.text(2.68, 2.18, "Radial hidden layer", ha="center",
            fontsize=9.0, fontweight="semibold", zorder=4)
    for x, radius, name in [(1.98, 0.14, "1"), (2.55, 0.24, "2"), (3.38, 0.20, "k")]:
        ax.add_patch(Circle((x, 1.71), radius, facecolor="#d8e7f5",
                            edgecolor=BLUE, linewidth=0.8, zorder=3))
        ax.plot(x, 1.71, ".", color=BLUE, markersize=2.8, zorder=4)
        ax.text(x, 1.24, rf"$\varphi_{{{name}}}$", ha="center", zorder=4)
    ax.text(2.97, 1.69, "…", ha="center", va="center", color=MUTED, zorder=4)
    box(ax, 4.61, y, 1.22, 0.64, "Linear readout", r"$\sum_j\theta_j\varphi_j$")
    box(ax, 6.10, y, 1.22, 0.64, "Solution output", r"$u_k(\mathbf{x})$",
        color=TEAL, fill="#edf6f3")
    box(ax, 6.10, 0.53, 1.22, 0.56, "Boundary factor", r"$d(\mathbf{x})$",
        color=TEAL, fill="#edf6f3")
    box(ax, 3.55, 0.49, 2.35, 0.56, "Physics-informed fit",
        r"$-\Delta [d\,\varphi_j]$ at collocation points", color=TEAL, fill="#edf6f3")
    arrow(ax, (1.25, y), (1.61, y))
    arrow(ax, (3.75, y), (3.98, y))
    arrow(ax, (5.24, y), (5.47, y))
    arrow(ax, (6.10, 0.83), (6.10, 1.39), color=TEAL)
    line(ax, [(0.67, 1.39), (0.67, 0.49), (2.34, 0.49)], color=TEAL, dashed=True)
    line(ax, [(4.74, 0.49), (5.28, 0.49), (5.28, 1.10), (4.61, 1.10)],
         color=TEAL, dashed=True)
    arrow(ax, (4.61, 1.10), (4.61, 1.39), color=TEAL, dashed=True)
    save(fig, folder, "fig01_architecture")


def workflow(folder):
    fig, ax = canvas(6.8, 3.46)
    box(ax, 1.22, 2.97, 2.05, 0.62, "Screen initial features",
        "Normalize and apply the cap")
    box(ax, 4.25, 2.97, 2.28, 0.62, "Fit the active network",
        "Select ridge weight and rank columns")
    ax.add_patch(Polygon([(2.82, 1.88), (4.25, 2.49), (5.68, 1.88), (4.25, 1.27)],
                         closed=True, facecolor="#f2f7fc", edgecolor=BLUE,
                         linewidth=1.05, zorder=2))
    ax.text(4.25, 1.92, "Feasible addition", ha="center", va="center",
            fontweight="semibold", zorder=3)
    ax.text(4.25, 1.71, "within the budget?", ha="center", va="center",
            fontsize=8.3, zorder=3)
    box(ax, 1.22, 1.88, 1.94, 0.61, "Add one feature", "First feasible candidate",
        color=TEAL, fill="#edf6f3")
    box(ax, 4.25, 0.76, 2.36, 0.62, "Test exchanges",
        "Check objective, validation and cap", color=ORANGE, fill="#fdf5ee")
    box(ax, 1.22, 0.76, 1.94, 0.62, "Return fitted network", "Evaluate on the test grid",
        color=TEAL, fill="#edf6f3")
    arrow(ax, (2.27, 2.97), (3.08, 2.97))
    arrow(ax, (4.25, 2.62), (4.25, 2.5))
    arrow(ax, (2.8, 1.88), (2.21, 1.88), color=TEAL)
    ax.text(2.51, 1.99, "Yes", ha="center", fontsize=8, color=TEAL)
    line(ax, [(1.22, 2.21), (1.22, 2.43), (3.22, 2.43)], color=TEAL)
    arrow(ax, (3.22, 2.43), (3.22, 2.63), color=TEAL)
    arrow(ax, (4.25, 1.25), (4.25, 1.09), color=ORANGE)
    ax.text(4.41, 1.19, "No", ha="left", va="center", fontsize=8, color=ORANGE)
    arrow(ax, (3.05, 0.76), (2.21, 0.76))
    ax.text(2.62, 0.87, "Stop", ha="center", fontsize=8, color=MUTED)
    line(ax, [(5.45, 0.76), (6.56, 0.76), (6.56, 2.97)], color=TEAL)
    arrow(ax, (6.56, 2.97), (5.42, 2.97), color=TEAL)
    ax.text(6.41, 1.84, "Accept exchange", ha="center", va="center",
            rotation=90, fontsize=8, color=TEAL)
    save(fig, folder, "fig02_workflow")


def solution_1d(replay, folder):
    with (
        np.load(replay / "solutions" / "multiscale_4_adaptive_spectral.npz") as as_run,
        np.load(replay / "solutions" / "multiscale_4_adaptive_ridge.npz") as ar_run,
    ):
        x = as_run["points"][:, 0]
        exact = as_run["exact"]
        as_pred = as_run["approximation"]
        ar_pred = ar_run["approximation"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.58), layout="constrained")
    left.plot(x, exact, color=INK, lw=1.8, label="Exact")
    left.plot(x, as_pred, "--", color=TEAL, lw=1.15, label="AS")
    left.set(title="(a) Solution profile", ylabel=r"$u(x)$")
    left.legend(frameon=False, loc="lower center", ncols=2, fontsize=8)
    right.axhline(0, linewidth=0.65, color=LINE)
    right.plot(x, 1000 * (as_pred - exact), color=TEAL, lw=1.4, label="AS")
    right.plot(x, 1000 * (ar_pred - exact), "--", color=ORANGE, lw=1.2, label="AR")
    right.set(title="(b) Signed solution error", ylabel=r"$10^3\,(u_k-u^\star)$")
    right.legend(frameon=False, ncols=2, fontsize=8, loc="upper center")
    right.set_ylim(-0.70, 0.75)
    for ax in (left, right):
        ax.set(xlabel=r"$x$", xlim=(0, 1), xticks=np.linspace(0, 1, 6))
        ax.grid(axis="y", color=GRAY, linewidth=0.55)
        ax.set_axisbelow(True)
    save(fig, folder, "fig03_solution_1d")


def solution_2d(replay, folder):
    with np.load(replay / "solutions" / "2d_4_adaptive_spectral.npz") as run:
        points = run["points"]
        nx = len(np.unique(points[:, 0]))
        ny = len(np.unique(points[:, 1]))
        exact = run["exact"].reshape(ny, nx)
        pred = run["approximation"].reshape(ny, nx)
        res = np.abs(run["residual"].reshape(ny, nx))
    xgrid = points[:, 0].reshape(ny, nx)
    ygrid = points[:, 1].reshape(ny, nx)
    err = np.abs(pred - exact)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.38), layout="constrained")
    titles = ["(a) Exact solution", "(b) Adaptive spectral solution",
              "(c) Absolute solution error", "(d) Absolute strong residual"]
    fields = [exact, pred, err, res]
    vlim = max(float(exact.max()), float(pred.max()))
    maps = ["viridis", "viridis", "magma", "cividis"]
    colors = []
    for ax, title, field, cmap in zip(axes.ravel(), titles, fields, maps):
        lim = vlim if cmap == "viridis" else field.max()
        colors.append(ax.pcolormesh(
            xgrid, ygrid, field, cmap=cmap, vmin=0, vmax=lim,
            shading="nearest", rasterized=True,
        ))
        ax.set(title=title, xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(length=2.5, width=0.65, labelsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$y$")
    for ax in axes[1, :]:
        ax.set_xlabel(r"$x$")
    for ax in axes[0, :]:
        ax.tick_params(labelbottom=False)

    c0 = fig.colorbar(colors[1], ax=list(axes[0, :]), ticks=[0, 0.5, 1.0],
                      fraction=0.036, pad=0.028)
    c1 = fig.colorbar(colors[2], ax=axes[1, 0], ticks=[0, 0.04, 0.08],
                      fraction=0.078, pad=0.03)
    c2 = fig.colorbar(colors[3], ax=axes[1, 1], ticks=[0, 20, 40, 59],
                      fraction=0.078, pad=0.03)
    for c in (c0, c1, c2):
        c.outline.set_linewidth(0.6)
        c.ax.tick_params(labelsize=8, length=2.2)
    save(fig, folder, "fig04_solution_2d")


def screening(replay, folder):
    rows = pd.read_csv(replay / "initial_screening.csv")
    stress = rows[rows["problem"] == "ill_conditioned"].sort_values("seed")
    fig, ax = plt.subplots(figsize=(6.8, 2.36), layout="constrained")
    ax.axvline(1000, color=ORANGE, ls="--", lw=1, label=r"Cap $K=10^3$")
    ax.hlines(stress["seed"], stress["condition_after"], stress["condition_before"],
              color=LINE, linewidth=1.1)
    ax.scatter(stress["condition_before"], stress["seed"], s=36, marker="D",
               color=BLUE, label="Before screening", zorder=3)
    ax.scatter(stress["condition_after"], stress["seed"], s=37, marker="o",
               color=TEAL, label="After screening", zorder=3)
    ax.set(xscale="log", xlim=(4, 2.5e8), ylim=(2.52, 5.48), yticks=[3, 4, 5],
           xlabel=r"Condition number of the normalized initial matrix, $\kappa_2$",
           ylabel="Sampling seed")
    ax.set_xticks([10**n for n in range(1, 9)])
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.grid(axis="x", which="major", color=GRAY, linewidth=0.55)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper center", bbox_to_anchor=(0.5, 1.16),
              frameon=False, ncols=3, fontsize=8)
    save(fig, folder, "fig05_screening")


def main():
    project = Path(__file__).resolve().parent
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=project / "replay")
    parser.add_argument("--output", type=Path, default=project / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    architecture(args.output)
    workflow(args.output)
    solution_1d(args.replay, args.output)
    solution_2d(args.replay, args.output)
    screening(args.replay, args.output)


if __name__ == "__main__":
    main()
