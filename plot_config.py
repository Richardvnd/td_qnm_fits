"""Figure sizes (single/double column of the journal) and the colour scheme."""

import matplotlib.pyplot as plt
import numpy as np


class PlotConfig:
    style = "stylesheet.mplstyle"
    fig_width = 246.0 / 72.27     # single column [in]
    fig_width_2 = 510.0 / 72.27   # double column [in]
    fig_height = fig_width / 1.618

    # Overtones n = 0..7 in viridis, compressed towards the bright end.
    colors = [plt.cm.viridis(0.95 * x ** 0.5) for x in np.linspace(0, 1, 8)]
    # Time markers, sequential in magma left to right: light ring (yellow) -> bounce -> t_stable (dark).
    color_lr = plt.cm.magma(0.78)
    color_bounce = plt.cm.magma(0.55)
    color_peak = "0.4"
    color_stable = plt.cm.magma(0.25)
    color_td = plt.cm.plasma(0.15)
    color_const = plt.cm.plasma(0.60)

    def colors2(self, n):
        """``n`` magma colours, trimmed of the extremes to stay visible on white."""
        return [plt.cm.magma(x) for x in np.linspace(0.1, 0.85, n)]

    def apply_style(self):
        plt.style.use(self.style)
