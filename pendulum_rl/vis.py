"""Rollout visualizations: film strips, trajectory cards, animations, learning curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch, Wedge

from .env import DT, PHI_LIMIT, POLE_LENGTH, RAIL_LIMIT
from .rollout import Episode

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
FAIL = "#d03b3b"  # status: critical (always paired with a text label)
FAIL_WASH = "#f7dede"

# Categorical slots, fixed order (validated CVD-safe on adjacent pairs).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
POLE = "#2a78d6"
TIME_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "time", ["#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"]
)

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
    }
)


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _time(ep: Episode) -> np.ndarray:
    return np.arange(len(ep.phi)) * DT


def _fell(ep: Episode) -> bool:
    return bool(abs(ep.phi[-1]) > PHI_LIMIT)


def _status(ep: Episode) -> str:
    t_end = (len(ep.phi) - 1) * DT
    if _fell(ep):
        return f"fell at t = {t_end:.2f} s  (return {ep.return_:.0f})"
    return f"balanced {t_end:.0f} s  (return {ep.return_:.0f})"


# ---------------------------------------------------------------------------
# Pendulum drawing primitives
# ---------------------------------------------------------------------------

CART_W, CART_H = 0.16, 0.07


def _draw_rail(ax, lo=-RAIL_LIMIT, hi=RAIL_LIMIT, ticks=True):
    ax.plot([lo, hi], [0, 0], color=AXIS, lw=2.5, zorder=1, solid_capstyle="butt")
    for end in (-RAIL_LIMIT, RAIL_LIMIT):
        if lo <= end <= hi:
            ax.plot([end, end], [-0.05, 0.05], color=INK_2, lw=2, zorder=1)
    if ticks:
        for xt in np.arange(-RAIL_LIMIT, RAIL_LIMIT + 1e-9, 0.25):
            if lo <= xt <= hi:
                ax.plot([xt, xt], [-0.025, 0.0], color=AXIS, lw=0.8, zorder=1)
    if lo <= 0 <= hi:
        ax.plot([0], [-0.045], marker="^", ms=4, color=MUTED, zorder=1)


def _failure_wedge(x: float):
    """Allowed pole angles (|phi| <= PHI_LIMIT), drawn from the hinge."""
    deg = np.degrees(PHI_LIMIT)
    return Wedge(
        (x, 0.0),
        POLE_LENGTH * 1.08,
        90 - deg,
        90 + deg,
        facecolor="#eef4fc",
        edgecolor="#b7d3f6",
        lw=0.6,
        zorder=0.5,
    )


class _PendulumArtist:
    """Cart + pole + fading tip trail + failure wedge on one axis; update per frame."""

    def __init__(self, ax, trail: int = 25):
        self.ax = ax
        self.trail = trail
        self.wedge = _failure_wedge(0.0)
        ax.add_patch(self.wedge)
        self.cart = FancyBboxPatch(
            (0, 0),
            CART_W,
            CART_H,
            boxstyle="round,pad=0,rounding_size=0.015",
            facecolor=INK_2,
            edgecolor="none",
            zorder=3,
        )
        ax.add_patch(self.cart)
        self.trail_lc = LineCollection([], linewidths=1.6, zorder=2, capstyle="round")
        ax.add_collection(self.trail_lc)
        (self.pole,) = ax.plot([], [], color=POLE, lw=3.2, zorder=4)
        (self.tip,) = ax.plot([], [], "o", color=POLE, ms=6, zorder=5)

    def update(self, ep: Episode, i: int, failed: bool = False):
        x, tx, tz = ep.cart_x[i], ep.tip_x[i], ep.tip_z[i]
        self.wedge.set_center((x, 0.0))
        self.cart.set_x(x - CART_W / 2)
        self.cart.set_y(-CART_H / 2)
        color = FAIL if failed else POLE
        self.pole.set_data([x, tx], [0.0, tz])
        self.pole.set_color(color)
        self.tip.set_data([tx], [tz])
        self.tip.set_color(color)
        j0 = max(0, i - self.trail)
        pts = np.stack([ep.tip_x[j0 : i + 1], ep.tip_z[j0 : i + 1]], axis=1)
        if len(pts) > 1:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            alphas = np.linspace(0.05, 0.6, len(segs))
            rgba = np.tile(matplotlib.colors.to_rgba(color), (len(segs), 1))
            rgba[:, 3] = alphas
            self.trail_lc.set_segments(segs)
            self.trail_lc.set_color(rgba)
        else:
            self.trail_lc.set_segments([])
        return [self.wedge, self.cart, self.trail_lc, self.pole, self.tip]


def _style_scene(ax, xlim, show_x=False):
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.1, POLE_LENGTH + 0.12)
    ax.grid(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_yticks([])
    if not show_x:
        ax.set_xticks([])


# ---------------------------------------------------------------------------
# Static figures
# ---------------------------------------------------------------------------


def draw_film_strip(fig, gridspec_row, ep: Episode, n_frames: int = 8, half_width: float = 0.38):
    """Row of snapshots evenly spaced in time. Each panel is centered on the cart;
    rail ticks (every 0.25 m) and the origin marker show how far the cart moved."""
    n = len(ep.phi)
    k = min(n_frames, n)
    idx = np.unique(np.linspace(0, n - 1, k).round().astype(int))
    sub = gridspec_row.subgridspec(1, n_frames, wspace=0.05)
    axes = []
    for j, i in enumerate(idx):
        ax = fig.add_subplot(sub[0, j])
        x = ep.cart_x[i]
        _draw_rail(ax, x - half_width, x + half_width)
        last_and_fell = (i == n - 1) and _fell(ep)
        _PendulumArtist(ax, trail=min(25, i)).update(ep, i, failed=last_and_fell)
        _style_scene(ax, (x - half_width, x + half_width))
        ax.set_title(
            f"t = {i * DT:.2f} s", fontsize=8, fontweight="normal", color=INK_2, loc="center"
        )
        label = "fell" if last_and_fell else f"x = {x:+.2f} m"
        ax.text(
            0.5,
            -0.02,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.5,
            color=FAIL if last_and_fell else MUTED,
            fontweight="bold" if last_and_fell else "normal",
        )
        axes.append(ax)
    return axes


def _phi_axis(ax, ep: Episode, color=POLE, label=None):
    t = _time(ep)
    ax.axhspan(PHI_LIMIT, 1, color=FAIL_WASH, lw=0, zorder=0)
    ax.axhspan(-1, -PHI_LIMIT, color=FAIL_WASH, lw=0, zorder=0)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.plot(t, ep.phi, color=color, lw=1.2, label=label, zorder=2)
    if _fell(ep):
        ax.plot(t[-1], ep.phi[-1], "x", color=FAIL, ms=7, mew=2, zorder=3)
    lim = max(PHI_LIMIT * 1.35, float(np.abs(ep.phi).max()) * 1.12)
    ax.set_ylim(-lim, lim)
    ax.set_ylabel(r"pole angle $\varphi$ (rad)")
    ax.text(
        0.995,
        0.98,
        "terminates",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        color=FAIL,
    )


def _x_axis(ax, ep: Episode, color=INK_2):
    t = _time(ep)
    ax.axhline(0, color=AXIS, lw=0.8)
    for lim in (-RAIL_LIMIT, RAIL_LIMIT):
        ax.axhline(lim, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.plot(t, ep.cart_x, color=color, lw=1.2)
    ax.set_ylim(-RAIL_LIMIT * 1.15, RAIL_LIMIT * 1.15)
    ax.set_ylabel("cart x (m)")
    ax.set_xlabel("time (s)")
    ax.text(
        0.995,
        (RAIL_LIMIT * 1.15 + RAIL_LIMIT) / (2.3 * RAIL_LIMIT),
        "rail end",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=MUTED,
    )


def _phase_axis(ax, ep: Episode, fig):
    phi = ep.observations[:, 1]
    phidot = ep.observations[:, 3]
    pts = np.stack([phi, phidot], axis=1).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    ymax = max(1.0, float(np.abs(phidot).max()) * 1.1)
    ax.axvspan(PHI_LIMIT, 1, color=FAIL_WASH, lw=0, zorder=0)
    ax.axvspan(-1, -PHI_LIMIT, color=FAIL_WASH, lw=0, zorder=0)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)
    t = _time(ep)
    lc = LineCollection(segs, cmap=TIME_CMAP, array=t[1:], linewidths=0.6, alpha=0.6, zorder=2)
    ax.add_collection(lc)
    ax.plot(phi[0], phidot[0], "o", color=INK, ms=6, zorder=3)
    halo = [matplotlib.patheffects.withStroke(linewidth=2.5, foreground=SURFACE)]
    ax.annotate(
        "start",
        (phi[0], phidot[0]),
        xytext=(-8, 8),
        textcoords="offset points",
        ha="right",
        fontsize=7.5,
        color=INK,
        path_effects=halo,
    )
    end_color = FAIL if _fell(ep) else INK
    ax.plot(
        phi[-1],
        phidot[-1],
        "o",
        color=end_color,
        ms=6,
        zorder=3,
        markeredgecolor=SURFACE,
        markeredgewidth=1,
    )
    right = phi[-1] < 0  # put the label on the side facing the center
    ax.annotate(
        "fell" if _fell(ep) else "end",
        (phi[-1], phidot[-1]),
        xytext=(8 if right else -8, -12),
        ha="left" if right else "right",
        textcoords="offset points",
        fontsize=7.5,
        color=end_color,
        path_effects=halo,
    )
    xlim = max(PHI_LIMIT * 1.35, float(np.abs(phi).max()) * 1.12)
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ymax, ymax)
    ax.set_xlabel(r"$\varphi$ (rad)")
    ax.set_ylabel(r"$\dot\varphi$ (rad/s)")
    ax.set_title("Phase portrait", fontsize=9)
    cb = fig.colorbar(lc, ax=ax, fraction=0.05, pad=0.03)
    cb.locator = matplotlib.ticker.MaxNLocator(4)
    cb.update_ticks()
    cb.set_label("time (s)", color=INK_2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelcolor=INK_2)


def _card(fig, outer, ep: Episode, title: str):
    """One trajectory card: film strip / phi(t) / x(t) / phase portrait."""
    g = outer.subgridspec(
        3, 2, height_ratios=[1.25, 1, 1], width_ratios=[2.4, 1], hspace=0.45, wspace=0.18
    )
    strip = draw_film_strip(fig, g[0, :], ep)
    strip[0].text(
        0.0,
        1.32,
        title,
        transform=strip[0].transAxes,
        fontsize=11,
        fontweight="bold",
        color=INK,
        va="bottom",
    )
    strip[0].text(
        0.0,
        1.17,
        _status(ep),
        transform=strip[0].transAxes,
        fontsize=8.5,
        color=FAIL if _fell(ep) else INK_2,
        va="bottom",
    )
    ax_ph = fig.add_subplot(g[1, 0])
    ax_x = fig.add_subplot(g[2, 0], sharex=ax_ph)
    _phi_axis(ax_ph, ep)
    _x_axis(ax_x, ep)
    plt.setp(ax_ph.get_xticklabels(), visible=False)
    t_end = max(_time(ep)[-1], 4 * DT)
    ax_ph.set_xlim(0, t_end)
    _phase_axis(fig.add_subplot(g[1:, 1]), ep, fig)


def plot_trajectory(ep: Episode, path: str | Path, title: str = "Rollout") -> Path:
    """Full trajectory card for one episode."""
    path = _ensure_parent(path)
    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(1, 1, left=0.07, right=0.94, top=0.86, bottom=0.08)
    _card(fig, gs[0], ep, title)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_before_after(
    before: Episode, after: Episode, path: str | Path, titles=("Before training", "After training")
) -> Path:
    """Two trajectory cards stacked: initial policy vs trained policy."""
    path = _ensure_parent(path)
    fig = plt.figure(figsize=(11, 12))
    gs = fig.add_gridspec(2, 1, left=0.07, right=0.94, top=0.93, bottom=0.05, hspace=0.42)
    _card(fig, gs[0], before, titles[0])
    _card(fig, gs[1], after, titles[1])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_path_in_space(episodes: dict[str, Episode], path: str | Path, n_sticks: int = 60) -> Path:
    """Stroboscopic (x, z) view: the whole rail, pole drawn at evenly spaced times
    and colored by time, with the full tip path underneath. One panel per episode."""
    path = _ensure_parent(path)
    k = len(episodes)
    fig, axes = plt.subplots(
        k, 1, figsize=(10, 2.6 * k + 0.8), squeeze=False, gridspec_kw={"hspace": 0.55}
    )
    for ax, (name, ep) in zip(axes[:, 0], episodes.items()):
        _draw_rail(ax)
        n = len(ep.phi)
        t = _time(ep)
        tmax = max(t[-1], DT)
        ax.plot(ep.tip_x, ep.tip_z, color=MUTED, lw=0.6, alpha=0.6, zorder=1)
        idx = np.unique(np.linspace(0, n - 1, min(n_sticks, n)).round().astype(int))
        for i in idx:
            c = TIME_CMAP(t[i] / tmax)
            ax.plot(
                [ep.cart_x[i], ep.tip_x[i]], [0, ep.tip_z[i]], color=c, lw=1.1, alpha=0.75, zorder=2
            )
        i = n - 1
        end_c = FAIL if _fell(ep) else INK
        ax.plot([ep.cart_x[i], ep.tip_x[i]], [0, ep.tip_z[i]], color=end_c, lw=2.6, zorder=3)
        ax.plot([ep.cart_x[i]], [0], "s", color=end_c, ms=6, zorder=3)
        _style_scene(ax, (-RAIL_LIMIT - 0.08, RAIL_LIMIT + 0.08), show_x=True)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.set_title(name, fontsize=10, pad=10)
        ax.text(
            1.0,
            1.06,
            _status(ep),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color=FAIL if _fell(ep) else INK_2,
        )
    axes[-1, 0].set_xlabel("cart / tip x (m)")
    sm = plt.cm.ScalarMappable(cmap=TIME_CMAP, norm=plt.Normalize(0, 1))
    cax = axes[-1, 0].inset_axes([0.3, -0.62, 0.4, 0.07])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1], labels=["episode start", "episode end"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelcolor=INK_2, length=0)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_checkpoint_progress(
    episodes: dict[str, Episode],
    path: str | Path,
    title: str = "Pole angle at training checkpoints",
) -> Path:
    """Small multiples of phi(t) for rollouts at successive checkpoints."""
    path = _ensure_parent(path)
    k = len(episodes)
    fig, axes = plt.subplots(k, 1, figsize=(9, 1.25 * k + 0.6), sharex=True, squeeze=False)
    t_max = max(_time(ep)[-1] for ep in episodes.values())
    for ax, (name, ep) in zip(axes[:, 0], episodes.items()):
        _phi_axis(ax, ep)
        ax.set_ylabel("")
        ax.set_yticks([-PHI_LIMIT, 0, PHI_LIMIT])
        ax.texts[-1].set_visible(False)
        ax.set_title(
            f"{name}  ·  {_status(ep)}",
            fontsize=8.5,
            fontweight="normal",
            color=FAIL if _fell(ep) else INK_2,
        )
    axes[0, 0].set_xlim(0, t_max)
    axes[-1, 0].set_xlabel("time (s)")
    fig.supylabel(r"pole angle $\varphi$ (rad)   [red = terminates]", fontsize=9, color=INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Learning curves
# ---------------------------------------------------------------------------


def _read_csv(csv_path) -> np.ndarray:
    rows = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if rows.size == 0:
        raise ValueError(f"No rows in {csv_path}")
    return np.atleast_1d(rows)


def plot_learning_curves(
    runs: dict[str, str | Path],
    path: str | Path,
    max_return: float = 1000.0,
    title: str = "Evaluation return vs environment steps",
) -> Path:
    """Overlay several runs (label -> train.csv). Mean line + ±1 std band, direct-labeled."""
    path = _ensure_parent(path)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axhline(max_return, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(
        1.0,
        max_return * 1.01,
        f"max return ({max_return:.0f} steps upright)",
        va="bottom",
        ha="right",
        fontsize=8,
        color=INK_2,
        transform=ax.get_yaxis_transform(),
    )
    for k, (label, csv_path) in enumerate(runs.items()):
        rows = _read_csv(csv_path)
        steps = rows["timesteps"] / 1000.0
        mean_r = rows["mean_return"]
        c = SERIES[k]
        if "std_return" in rows.dtype.names:
            std = rows["std_return"]
            ax.fill_between(
                steps,
                np.clip(mean_r - std, 0, None),
                np.clip(mean_r + std, None, max_return),
                color=c,
                alpha=0.12,
                lw=0,
                zorder=1,
            )
        ax.plot(steps, mean_r, color=c, lw=2, label=label, zorder=2 + k)
    ax.set_ylim(0, max_return * 1.08)
    ax.set_xlim(left=0)
    ax.set_xlabel("environment steps (thousands)")
    ax.set_ylabel("eval mean return")
    ax.set_title(title)
    if len(runs) > 1:
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncol=len(runs), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_learning_curve(
    csv_path: str | Path, out_path: str | Path, label: str = "eval return"
) -> Path:
    return plot_learning_curves({label: csv_path}, out_path, title="Training curve")


def plot_training_diagnostics(
    csv_path: str | Path, path: str | Path, title: str = "PPO diagnostics"
) -> Path:
    """Small multiples of every logged metric vs steps (return, losses, entropy...)."""
    path = _ensure_parent(path)
    rows = _read_csv(csv_path)
    skip = {"timesteps", "iteration", "std_return"}
    cols = [c for c in rows.dtype.names if c not in skip]
    pretty = {
        "mean_return": "eval mean return",
        "policy_loss": "policy loss",
        "baseline_loss": "baseline loss (squared error to return-to-go)",
        "value_loss": "value loss",
        "entropy": "policy entropy",
        "approx_kl": "approx. KL divergence d_KL(θ′, θ)",
        "clip_frac": "fraction of ratios clipped",
        "explained_var": "baseline explained variance",
    }
    n = len(cols)
    ncol = min(n, 2)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(4.2 * ncol, 2.3 * nrow + 0.5), sharex=True, squeeze=False
    )
    steps = rows["timesteps"] / 1000.0
    # skip the iteration-0 row for losses (nothing trained yet)
    for ax, col in zip(axes.flat, cols):
        y = rows[col]
        s = steps
        if col != "mean_return" and len(y) > 1:
            s, y = s[1:], y[1:]
        ax.plot(s, y, color=SERIES[0], lw=1.6)
        ax.set_title(pretty.get(col, col), fontsize=9, fontweight="normal", color=INK_2)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for j in range(ncol):  # x labels on the lowest visible panel of each column
        visible = [axes[i, j] for i in range(nrow) if axes[i, j].get_visible()]
        visible[-1].set_xlabel("environment steps (thousands)")
        visible[-1].xaxis.set_tick_params(labelbottom=True)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------


def save_gif(
    frames: list[np.ndarray], path: str | Path, fps: int = 30, max_frames: int = 200
) -> Path:
    """Save MuJoCo-rendered frames (collect the episode with render=True)."""
    path = _ensure_parent(path)
    if not frames:
        raise ValueError("No frames to save; collect the episode with render=True.")
    import imageio.v2 as imageio

    if len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[i] for i in idx]
    imageio.mimsave(path, frames, fps=fps, loop=0)
    return path


def animate_episodes(
    episodes: dict[str, Episode],
    path: str | Path,
    fps: int = 25,
    max_frames: int = 250,
    dpi: int = 90,
) -> Path:
    """Side-by-side schematic animation, one column per episode.

    Top: cart on the full rail with the allowed-angle wedge and a fading tip trail.
    Bottom: phi(t) drawn as it happens, with the termination band.
    Episodes that end early freeze on their last frame and say so."""
    import imageio.v2 as imageio

    path = _ensure_parent(path)
    names = list(episodes)
    eps = [episodes[k] for k in names]
    n_max = max(len(ep.phi) for ep in eps)
    stride = max(1, int(np.ceil(n_max / max_frames)))
    speed = stride * fps * DT
    t_max = (n_max - 1) * DT

    k = len(eps)
    fig = plt.figure(figsize=((4.6 if k <= 2 else 3.6) * k, 4.0))
    gs = fig.add_gridspec(
        2,
        k,
        height_ratios=[1.25, 1],
        left=0.07,
        right=0.98,
        top=0.86,
        bottom=0.12,
        hspace=0.35,
        wspace=0.18,
    )
    scenes, traces, clocks, statuses = [], [], [], []
    for j, (name, ep) in enumerate(zip(names, eps)):
        ax = fig.add_subplot(gs[0, j])
        _draw_rail(ax)
        _style_scene(ax, (-RAIL_LIMIT - 0.08, RAIL_LIMIT + 0.08))
        ax.set_title(name, fontsize=10, loc="left")
        scenes.append(_PendulumArtist(ax))
        clocks.append(
            ax.text(
                1.0,
                1.04,
                "",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.5,
                color=INK_2,
                family="monospace",
            )
        )
        statuses.append(
            ax.text(
                0.0,
                0.98,
                "",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                fontweight="bold",
                color=FAIL,
            )
        )
        axt = fig.add_subplot(gs[1, j])
        axt.axhspan(PHI_LIMIT, 1, color=FAIL_WASH, lw=0)
        axt.axhspan(-1, -PHI_LIMIT, color=FAIL_WASH, lw=0)
        axt.axhline(0, color=AXIS, lw=0.8)
        axt.set_xlim(0, t_max)
        axt.set_ylim(-PHI_LIMIT * 1.35, PHI_LIMIT * 1.35)
        axt.set_xlabel("time (s)")
        if j == 0:
            axt.set_ylabel(r"$\varphi$ (rad)")
        (line,) = axt.plot([], [], color=POLE, lw=1.1)
        traces.append(line)
    fig.text(
        0.01,
        0.96,
        f"Playback {speed:.0f}× real time" if speed >= 1.5 else "Real time",
        fontsize=8,
        color=MUTED,
    )

    frames = []
    for f in [*range(0, n_max - 1, stride), n_max - 1]:
        for j, ep in enumerate(eps):
            n = len(ep.phi)
            i = min(f, n - 1)
            done_early = f >= n - 1 and _fell(ep)
            scenes[j].update(ep, i, failed=done_early)
            traces[j].set_data(_time(ep)[: i + 1], ep.phi[: i + 1])
            traces[j].set_color(FAIL if done_early else POLE)
            clocks[j].set_text(f"t = {i * DT:5.2f} s")
            statuses[j].set_text(f"FELL at t = {(n - 1) * DT:.2f} s" if done_early else "")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    frames += [frames[-1]] * fps  # hold the final frame for a second
    plt.close(fig)
    imageio.mimsave(path, frames, fps=fps, loop=0)
    return path


# ---------------------------------------------------------------------------
# Multi-seed summaries
# ---------------------------------------------------------------------------


def _curve_on_grid(csv_path, grid: np.ndarray) -> np.ndarray:
    """Eval return as a step function of env steps (last eval at or before each grid point)."""
    rows = _read_csv(csv_path)
    steps, ret = rows["timesteps"], rows["mean_return"]
    idx = np.searchsorted(steps, grid, side="right") - 1
    out = ret[np.clip(idx, 0, None)].astype(float)
    out[grid > steps[-1]] = np.nan
    return out


def plot_learning_curves_seeds(
    runs: dict[str, list],
    path: str | Path,
    max_return: float = 1000.0,
    grid_step: int = 500,
    colors: list | None = None,
) -> Path:
    """label -> list of train.csv (one per seed). Small multiples, one panel per configuration:
    every seed as a thin line, median across seeds bold. Shows bimodal outcomes that a mean hides."""
    path = _ensure_parent(path)
    last = max(_read_csv(c)["timesteps"][-1] for cs in runs.values() for c in cs)
    grid = np.arange(0, last + grid_step, grid_step)
    k = len(runs)
    ncol = 2 if k > 1 else 1
    nrow = int(np.ceil(k / ncol))
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(5.0 * ncol, 2.9 * nrow + 0.5), sharex=True, sharey=True, squeeze=False
    )
    for j, (ax, (label, csvs)) in enumerate(zip(axes.flat, runs.items())):
        c = colors[j] if colors is not None else SERIES[j]
        curves = np.stack([_curve_on_grid(p, grid) for p in csvs])
        ax.axhline(max_return, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
        for cv in curves:
            ax.step(grid / 1000.0, cv, where="post", color=c, lw=1, alpha=0.45, zorder=2)
        valid = ~np.isnan(curves).any(axis=0)
        ax.step(
            grid[valid] / 1000.0,
            np.median(curves[:, valid], axis=0),
            where="post",
            color=c,
            lw=2.4,
            zorder=3,
        )
        solved = sum(np.any(_read_csv(p)["mean_return"] >= max_return) for p in csvs)
        kept = int(sum(_read_csv(p)["mean_return"][-1] >= max_return for p in csvs))
        ax.set_title(label, fontsize=10)
        ax.text(
            1.0,
            1.02,
            f"{solved}/{len(csvs)} seeds reach {max_return:.0f}, {kept}/{len(csvs)} end there",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color=INK_2,
        )
        ax.set_ylim(0, max_return * 1.08)
        ax.set_xlim(0, grid[-1] / 1000.0)
    for ax in axes.flat[k:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("environment steps (thousands)")
    for ax in axes[:, 0]:
        ax.set_ylabel("eval mean return")
    fig.suptitle(
        "Evaluation return per seed (thin) and median across seeds (bold)",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_seed_metrics(
    table: dict[str, dict[str, list[float]]], path: str | Path, metrics: dict[str, str]
) -> Path:
    """Dot plot, one panel per metric: rows = configurations, one dot per seed, tick = mean.

    table[config][metric] -> list of per-seed values; metrics maps metric key -> axis label."""
    path = _ensure_parent(path)
    configs = list(table)
    m = len(metrics)
    fig, axes = plt.subplots(1, m, figsize=(3.3 * m, 0.45 * len(configs) + 1.3), sharey=True)
    axes = np.atleast_1d(axes)
    ypos = np.arange(len(configs))[::-1]
    rng = np.random.default_rng(0)
    for ax, (key, label) in zip(axes, metrics.items()):
        for k, (cfg, y) in enumerate(zip(configs, ypos)):
            vals = np.asarray(table[cfg][key], dtype=float)
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(
                vals, y + jitter, s=34, color=SERIES[k], edgecolor=SURFACE, linewidth=1, zorder=3
            )
            finite = vals[np.isfinite(vals)]
            if len(finite):
                ax.plot([finite.mean()] * 2, [y - 0.3, y + 0.3], color=INK, lw=1.6, zorder=4)
        ax.set_title(label, fontsize=9, fontweight="normal", color=INK_2)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(left=0)
    axes[0].set_yticks(ypos, configs)
    axes[0].tick_params(axis="y", length=0)
    fig.suptitle(
        "Per-seed results (dots = seeds, bar = mean)",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
