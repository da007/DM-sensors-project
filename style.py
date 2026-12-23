"""Единое оформление графиков."""

import matplotlib

matplotlib.use("Agg")  # построение без окна, только запись в файл
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, ScalarFormatter

import config as c

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
ACCENT, GRAY = "#257de0", "#b8b8b8"

# Из желаемых шрифтов берутся только установленные, чтобы не было предупреждений.
_installed = {f.name for f in font_manager.fontManager.ttflist}
FONTS = [n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in _installed]

plt.rcParams.update(
    {
        "font.family": FONTS,
        "font.size": 11,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": MUTED,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "legend.frameon": False,
        "svg.fonttype": "none",
    }
)


def _comma(value: float, _pos=None) -> str:
    """Число с десятичной запятой."""
    return f"{value:.6g}".replace(".", ",")


def save(fig, name: str) -> None:
    """Сохраняет рисунок в папку results; на числовых осях ставит десятичную запятую."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(FuncFormatter(_comma))
    fig.tight_layout()
    fig.savefig(c.RESULTS / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
