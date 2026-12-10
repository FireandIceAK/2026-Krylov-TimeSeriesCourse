"""Визуализация цепочек временного ряда (стиль близкий к туториалу STUMPY)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


PathLike = Union[str, Path]


def _cmap(n: int):
    base = colormaps.get_cmap("viridis")
    return [base(i / max(n - 1, 1)) for i in range(n)]


def _maybe_save(fig: plt.Figure, save_path: Optional[PathLike]) -> None:
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight", facecolor="white")


def plot_series(ts: np.ndarray, title: str = "Временной ряд", save_path: Optional[PathLike] = None):
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(ts, color="black", lw=1.1)
    ax.set_xlim(0, len(ts) - 1)
    ax.set_xlabel("Индекс")
    ax.set_ylabel("Значение")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    return fig, ax


def plot_chain_on_series(
    ts: np.ndarray,
    chain_idx: Sequence[int],
    m: int,
    title: Optional[str] = None,
    save_path: Optional[PathLike] = None,
):
    """Ряд чёрным + звенья цепочки цветом по порядку эволюции."""
    chain_idx = np.asarray(chain_idx, dtype=int)
    colors = _cmap(len(chain_idx))

    fig, ax = plt.subplots(figsize=(14, 3.4))
    ax.plot(ts, color="black", lw=1.0, zorder=1)

    for i, idx in enumerate(chain_idx):
        ax.plot(
            np.arange(idx, idx + m),
            ts[idx : idx + m],
            color=colors[i],
            lw=2.8,
            zorder=2,
        )
        ax.axvline(idx, color=colors[i], alpha=0.22, lw=1.0, zorder=0)

    ax.set_xlim(0, len(ts) - 1)
    ax.set_xlabel("Индекс")
    ax.set_ylabel("Значение")
    if title is None:
        title = (
            f"Самая длинная цепочка (m={m}, длина={len(chain_idx)}): "
            f"{chain_idx.tolist()}"
        )
    ax.set_title(title)

    sm = ScalarMappable(norm=Normalize(0, max(len(chain_idx) - 1, 1)), cmap="viridis")
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.015, fraction=0.025)
    cbar.set_label("порядок звена")
    cbar.set_ticks(range(len(chain_idx)))

    fig.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    return fig, ax


def plot_chain_links(
    ts: np.ndarray,
    chain_idx: Sequence[int],
    m: int,
    save_path: Optional[PathLike] = None,
):
    """Звенья рядом друг с другом (как в Tutorial_Time_Series_Chains)."""
    chain_idx = np.asarray(chain_idx, dtype=int)
    colors = _cmap(len(chain_idx))
    gap = 6

    fig, ax = plt.subplots(figsize=(14, 3.2))
    for i, idx in enumerate(chain_idx):
        y = np.asarray(ts[idx : idx + m], dtype=float)
        x = np.arange(m) + i * (m + gap)
        y_shift = y - np.min(y)
        ax.plot(x, y_shift, color=colors[i], lw=2.6)
        # тонкий разделитель между звеньями
        if i > 0:
            ax.axvline(x[0] - gap / 2, color="0.75", lw=0.8)
        ax.text(
            x.mean(),
            np.max(y_shift) + 0.01 * (np.max(y_shift) + 1e-9),
            f"{i}\n@{idx}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=colors[i],
            fontweight="bold",
        )

    ax.set_title("Звенья самой длинной цепочки")
    ax.set_xlabel("относительное время (звенья сдвинуты по горизонтали)")
    ax.set_yticks([])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    return fig, ax


def plot_links_overlay(
    ts: np.ndarray,
    chain_idx: Sequence[int],
    m: int,
    save_path: Optional[PathLike] = None,
):
    """Все звенья в z-нормировке на одном графике — видно эволюцию формы."""
    chain_idx = np.asarray(chain_idx, dtype=int)
    colors = _cmap(len(chain_idx))

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, idx in enumerate(chain_idx):
        y = np.asarray(ts[idx : idx + m], dtype=float)
        yz = (y - y.mean()) / (y.std() + 1e-12)
        ax.plot(yz, color=colors[i], lw=2.1, label=f"{i}: idx={idx}")

    ax.set_title("Эволюция формы звеньев (z-нормировка)")
    ax.set_xlabel("t внутри окна")
    ax.set_ylabel("z-score")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    return fig, ax


def plot_forecast(
    link_a: np.ndarray,
    link_b: np.ndarray,
    link_c_true: np.ndarray,
    link_c_pred: np.ndarray,
    idx_a: int,
    idx_b: int,
    idx_c: int,
    mse: float,
    save_path: Optional[PathLike] = None,
):
    """Истина vs прогноз последнего звена + остатки."""
    m = len(link_c_true)
    resid = link_c_true - link_c_pred

    fig, axes = plt.subplots(
        2, 1, figsize=(10.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [3.0, 1.3]}
    )

    axes[0].plot(link_a, color=colormaps["viridis"](0.2), lw=1.8, label=f"A @{idx_a}")
    axes[0].plot(link_b, color=colormaps["viridis"](0.55), lw=1.8, label=f"B @{idx_b}")
    axes[0].plot(link_c_true, color="black", lw=2.5, label=f"C истина @{idx_c}")
    axes[0].plot(
        link_c_pred,
        color="crimson",
        lw=2.5,
        ls="--",
        label="C прогноз = B + (B − A)",
    )
    axes[0].set_title(f"Прогноз последнего звена цепочки   |   MSE = {mse:.3e}")
    axes[0].set_ylabel("значение")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(True, alpha=0.25)

    axes[1].axhline(0.0, color="black", lw=0.9)
    axes[1].fill_between(np.arange(m), resid, 0.0, color="crimson", alpha=0.28)
    axes[1].plot(resid, color="crimson", lw=1.3)
    axes[1].set_ylabel("ошибка")
    axes[1].set_xlabel("t внутри окна")
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
    return fig, axes
