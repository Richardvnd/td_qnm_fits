"""Shared figure helpers; importing applies the stylesheet.

Linestyles: solid = analytical amplitudes, dashed = fit to analytical data, dotted = fit to RWZ data (cases.Case.fit_ls).
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator

from core import peak_frame_times, qnm_frequencies
from plot_config import PlotConfig

config = PlotConfig()
config.apply_style()

def overtone_groups(n_max):
    """Split overtones 0..n_max into a low and a high half."""
    mid = (n_max + 1) // 2
    return [list(range(mid)), list(range(mid, n_max + 1))]


TIME_MARKER_STYLE = dict(ls="-", lw=1.5, alpha=0.5)   # vertical time-marker lines


def mark_times(ax, meta, peak=False, stable=False, **kw):
    """Vertical lines at the light-ring and bounce times, optionally the peak and t_stable."""
    times = peak_frame_times(meta)
    style = {**TIME_MARKER_STYLE, **kw}
    ax.axvline(times["t_lr"], color=config.color_lr, **style)
    ax.axvline(times["t_bounce"], color=config.color_bounce, **style)
    if peak:
        ax.axvline(times["t_peak"], color=config.color_peak, **style)
    if stable:
        ax.axvline(times["t_stable"], color=config.color_stable, **style)


CONST_MARKER, CONST_MARKER_SIZE, CONST_MARKER_X = "<", 5.0, 0.985   # x in axes fraction


def mark_constants(ax, values, colors):
    """Left-pointing arrowheads on the right edge of ``ax`` at the late-time constant amplitudes."""
    for value, color in zip(np.abs(values), colors):
        ax.plot([CONST_MARKER_X], [value], ls="none", marker=CONST_MARKER, ms=CONST_MARKER_SIZE,
                color=color, mec=color, transform=ax.get_yaxis_transform(), clip_on=False, zorder=5)


def constant_marker_handle(label=r"$|\hat{A}_{\rm const}|$"):
    """Legend handle for :func:`mark_constants`."""
    return Line2D([0], [0], ls="none", marker=CONST_MARKER, ms=CONST_MARKER_SIZE, color="k", label=label)


def lambda_label(lam):
    """LaTeX label for ridge strength ``lam`` (lambda^2 in the paper)."""
    if lam == 0:
        return r"$\lambda^2=0$"
    exponent = np.log10(lam)
    if abs(exponent - round(exponent)) < 1e-9:
        return rf"$\lambda^2=10^{{{int(round(exponent))}}}$"
    return rf"$\lambda^2=10^{{{exponent:.1f}}}$"


GRID_HEIGHT, GRID_TOP, GRID_BOTTOM, GRID_HSPACE = 1.7, 0.93, 0.10, 0.1   # amplitude_grid layout


def single_column(nrows=2, top_in=0.04, bottom_in=0.17, left=0.17, right=0.94, hspace=0.08):
    """Column-width figure of ``nrows`` stacked panels, each as tall as an :func:`amplitude_grid` panel.

    ``top_in``/``bottom_in`` are margins in units of config.fig_height.
    """
    ax_h = config.fig_height * GRID_HEIGHT * (GRID_TOP - GRID_BOTTOM) / (2 + GRID_HSPACE)
    top, bottom = top_in * config.fig_height, bottom_in * config.fig_height
    fig_h = top + bottom + (nrows + hspace * (nrows - 1)) * ax_h
    fig, axes = plt.subplots(nrows, 1, figsize=(config.fig_width, fig_h), sharex=True, gridspec_kw={"hspace": hspace})
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=left, right=right, top=1 - top / fig_h, bottom=bottom / fig_h)
    axes[-1].set_xlabel(r"$t_0$ [$M$]")
    return fig, axes


def amplitude_grid(n_max, row_labels=("Co-rotating", "Counter-rotating"),
                   ylabel="Amplitude", height=GRID_HEIGHT, sharey="row"):
    """2x2 grid: rows co-/counter-rotating, columns low/high overtones. Returns (fig, axes, n_groups).

    ``sharey=False`` gives each column its own y-axis (right-column tick labels shown).
    """
    n_groups = overtone_groups(n_max)
    fig, axes = plt.subplots(
        2, 2,
        figsize=(config.fig_width_2, config.fig_height * height),
        sharex="col",
        sharey=sharey,
        gridspec_kw={"hspace": GRID_HSPACE, "wspace": 0.04 if sharey else 0.15},
    )
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.16, right=0.97, top=GRID_TOP, bottom=GRID_BOTTOM)

    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(f"{label}\n{ylabel}")
        if sharey:
            axes[row, 1].tick_params(labelleft=False)
    for col, group in enumerate(n_groups):
        axes[0, col].tick_params(labelbottom=False)
        axes[0, col].set_title(rf"$n = {group[0]}$" if len(group) == 1 else rf"$n = {group[0]}$--${group[-1]}$")
        axes[1, col].set_xlabel(r"$t_0$ [$M$]")
    return fig, axes, n_groups


def overtone_stack(n_max, ncols=2, width_ratios=None, **adjust):
    """One row per overtone, low/high-n blocks split by a hidden spacer row.

    Returns (fig, axes, grid_row, mid): ``grid_row(n)`` is overtone n's row; n < mid is the top block.
    """
    mid = (n_max + 1) // 2
    height_ratios = [1] * mid + [0.25] + [1] * (n_max + 1 - mid)
    gridspec_kw = {"hspace": 0.1, "wspace": 0.04, "height_ratios": height_ratios}
    if width_ratios is not None:
        gridspec_kw["width_ratios"] = width_ratios
    fig, axes = plt.subplots(n_max + 2, ncols,
                             figsize=(config.fig_width_2, config.fig_height * 3),
                             gridspec_kw=gridspec_kw)
    fig.set_layout_engine("none")
    fig.subplots_adjust(**{"left": 0.16, "right": 0.97, "top": 0.95, "bottom": 0.11,
                           **adjust})
    for ax in axes[mid]:
        ax.set_visible(False)
    return fig, axes, (lambda n: n if n < mid else n + 1), mid


def log_ylim(arrays, pad_frac=0.0):
    """(ymin, ymax) spanning the finite, positive values of ``arrays``, padded by ``pad_frac`` of the log range
    (min one decade)."""
    values = np.concatenate([np.ravel(np.abs(a)) for a in arrays])
    values = values[np.isfinite(values) & (values > 0)]
    lo, hi = np.log10(values.min()), np.log10(values.max())
    pad = pad_frac * max(hi - lo, 1.0)
    return 10 ** (lo - pad), 10 ** (hi + pad)


def plot_sweep_stack(t0_array, C_norm_list, labels, t_td, A_td, meta, modes, n_max,
                     x_lim, x_lim_high, y_log_pad, legend_ncol):
    """Overtone-per-row stack: analytical |A| (black) against one dashed fit per ``C_norm_list`` entry."""
    mode_col = {(sign, n): i for i, (_, _, n, sign) in enumerate(modes)}
    colors = config.colors2(len(C_norm_list))
    fig, axes, grid_row, mid = overtone_stack(n_max)

    for n in range(n_max + 1):
        xlim = x_lim if n < mid else x_lim_high
        mask_td = (t_td >= xlim[0]) & (t_td <= xlim[1])
        mask_t0 = (t0_array >= xlim[0]) & (t0_array <= xlim[1])

        row_vals = [C_norm[mask_t0, mode_col[(sign, n)]]
                    for sign in (1, -1) if (sign, n) in mode_col
                    for C_norm in C_norm_list]
        row_vals += [np.abs(A_td[p, n])[mask_td] for p in (0, 1)]
        row_ylim = log_ylim(row_vals, y_log_pad if n in (0, 1) else 0.0)

        for col, sign in enumerate((1, -1)):
            ax = axes[grid_row(n), col]
            ax.semilogy(t_td[mask_td], np.abs(A_td[col, n])[mask_td], color="k", lw=0.5)
            col_idx = mode_col.get((sign, n))
            if col_idx is not None:
                for color, C_norm in zip(colors, C_norm_list):
                    ax.semilogy(t0_array, C_norm[:, col_idx], color=color, ls="--", lw=0.6)
            mark_times(ax, meta, lw=0.5)
            ax.set_xlim(*xlim)
            if col == 0:   # drop the last tick so it does not run into the right column's first
                ticks = [x for x in ax.get_xticks() if xlim[0] <= x <= xlim[1]]
                ax.set_xticks(ticks[:-1])
            ax.set_ylim(*row_ylim)
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
            ax.text(0.06, 0.94, rf"$n={n}$", transform=ax.transAxes, va="top", ha="left")
            if col == 0:
                ax.set_ylabel(r"$|\hat{C}|$")
            else:
                ax.tick_params(labelleft=False)
            if n not in (mid - 1, n_max):
                ax.tick_params(labelbottom=False)

    axes[0, 0].set_title("Co-rotating")
    axes[0, 1].set_title("Counter-rotating")
    for col in range(2):
        axes[grid_row(n_max), col].set_xlabel(r"$t_0$ [$M$]")

    handles = [Line2D([0], [0], color=c, ls="--", lw=1.2, label=label)
               for c, label in zip(colors, labels)]
    handles.append(Line2D([0], [0], color="k", lw=1.0, label=r"$|\hat{A}(t)|$"))
    fig.legend(handles=handles, loc="lower center", ncol=legend_ncol, fontsize=6,
               frameon=False, bbox_to_anchor=(0.56, 0.0))
    return fig


def save(fig, name, case=None, **kw):
    """Save to figs/<name>.pdf (figs/<name>_<variant>.pdf for a cases.Case), with no minor ticks on log axes."""
    if case is not None:
        name = f"{name}_{case.key}"
    for ax in fig.axes + [child for ax in fig.axes for child in ax.child_axes]:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "log":
                axis.set_minor_locator(NullLocator())
    os.makedirs("figs", exist_ok=True)
    path = f"figs/{name}.pdf"
    fig.savefig(path, dpi=300, **kw)
    print(f"Saved {path}")
    return path


LOW_Y_LIM = (1e-2, 1e6)   # shared y range of the single-column low-overtone figures (03_, 05_)
LOW_LW = 0.65


def low_overtone_column(case, n_max, t0_array, fits, bands=None, x_lim=(-10.0, 39.0), y_lim=LOW_Y_LIM,
                        decay_corrected=True):
    """Single-column figure (co-/counter-rotating) of overtones n <= n_max: analytical |A(t)|, fitted |C(t0)|
    (``fits[(n, sign)]``), optional shaded ``bands = (low, high)`` dicts of the same shape, and constant arrows.

    ``decay_corrected=False`` draws every amplitude as it sits in the waveform at that time, |A| e^{Im(w) t} (fits at
    t = t0), with the late-time constants as thin decaying lines instead of arrows; ``y_lim=None`` then auto-scales."""
    t_td, A_td = case.amplitudes(n_max)
    A_const = case.constants(n_max)
    in_range = (t_td >= x_lim[0]) & (t_td <= x_lim[1])
    t_in = t_td[in_range]
    gamma = {(n, sign): qnm_frequencies([(2, 2, n, sign)])[0].imag for n in range(n_max + 1) for sign in (1, -1)}
    decay = (lambda n, sign, t: 1.0) if decay_corrected else (lambda n, sign, t: np.exp(gamma[(n, sign)] * t))
    fig, axes = single_column()
    for row, (ax, sign, label) in enumerate(zip(axes, (1, -1), ("Co-rotating", "Counter-rotating"))):
        curves = []
        for n in range(n_max + 1):
            color = config.colors[n]
            A_n = np.abs(A_td[row, n])[in_range] * decay(n, sign, t_in)
            ax.semilogy(t_in, A_n, color=color, lw=LOW_LW, label=rf"$n={n}$")
            if bands is not None:
                ax.fill_between(t0_array, bands[0][(n, sign)] * decay(n, sign, t0_array),
                                bands[1][(n, sign)] * decay(n, sign, t0_array), color=color, alpha=0.25, lw=0)
            ax.semilogy(t0_array, fits[(n, sign)] * decay(n, sign, t0_array), color=color, lw=LOW_LW, ls=case.fit_ls)
            if not decay_corrected and np.isfinite(A_const[row, n]):
                ax.semilogy(t_in, abs(A_const[row, n]) * decay(n, sign, t_in), color=color, lw=0.4, ls="-.",
                            alpha=0.7)
            curves.append(A_n)
        if decay_corrected:
            mark_constants(ax, A_const[row], [config.colors[n] for n in range(n_max + 1)])
        mark_times(ax, case.meta, stable=True)
        ax.set_xlim(*x_lim)
        ax.set_ylim(*(y_lim if y_lim is not None else log_ylim(curves, 0.08)))
        ax.set_ylabel(f"{label}\nAmplitude")
    axes[0].add_artist(axes[0].legend(loc="upper left" if decay_corrected else "lower left", fontsize=7, ncol=2,
                                      handlelength=1.5, labelspacing=0.3, columnspacing=0.8))
    const_handle = (constant_marker_handle() if decay_corrected else
                    Line2D([0], [0], color="k", lw=0.4, ls="-.", label=r"$|\hat{A}_{\rm const}|$"))
    style = dict(loc="lower right", ncol=3) if decay_corrected else dict(loc="lower left", ncol=1)
    (axes[0] if decay_corrected else axes[1]).legend(
        handles=[Line2D([0], [0], color="k", lw=LOW_LW, label=r"$|\hat{A}(t)|$"),
                 Line2D([0], [0], color="k", lw=LOW_LW, ls=case.fit_ls, label=r"$|\hat{C}(t_0)|$"),
                 const_handle],
        fontsize=7, columnspacing=0.8, handlelength=1.5, handletextpad=0.4, borderaxespad=0.2, **style)
    fig.align_ylabels(axes)
    return fig


def comparison_column(case, n_max, t0_array, fits, faint, label, faint_label, y_lims, faint_alpha=0.5):
    """low_overtone_column with a second set of fits (``faint``, drawn at ``faint_alpha``) for comparison, the n =
    legend in one column (top panel, upper left) and a ``label`` / ``faint_label`` legend in the bottom panel."""
    from matplotlib.legend import Legend
    fig = low_overtone_column(case, n_max, t0_array, fits)
    ax0, ax1 = fig.axes[:2]
    for ax, sign, lim in zip((ax0, ax1), (1, -1), y_lims):
        for n in range(n_max + 1):
            ax.semilogy(t0_array, faint[(n, sign)], color=config.colors[n], lw=LOW_LW, ls=case.fit_ls,
                        alpha=faint_alpha)
        ax.set_ylim(*lim)
    for child in ax0.get_children():   # replace the two-column n = legend
        if isinstance(child, Legend) and child is not ax0.get_legend():
            child.remove()
    style = ax0.get_legend()
    ax0.add_artist(ax0.legend(loc="upper left", fontsize=7, handlelength=1.5, labelspacing=0.3))
    ax0.add_artist(style)
    ax1.legend(handles=[Line2D([0], [0], color="k", lw=LOW_LW, ls=case.fit_ls, label=label),
                        Line2D([0], [0], color="k", lw=LOW_LW, ls=case.fit_ls, alpha=faint_alpha,
                               label=faint_label)],
               fontsize=7, loc="upper left", handlelength=1.5, labelspacing=0.3)
    return fig
