"""Shared paper-style settings for matrix heatmaps."""

import numpy as np
from matplotlib import colors
import matplotlib.pyplot as plt
from figures.format import paper


FIGURE_WIDTH         = paper.SINGLE_COLUMN_WIDTH_IN        # Width follows the paper's single-column format.
LEFT_MARGIN          = .13                                # Fraction reserved for voltage labels.
RIGHT_MARGIN         = .85                                # Right boundary before outer colorbar tick labels.
TOP_SPACE_IN         = .55                                # Compact room for title and normalization note.
BOTTOM_SPACE_IN      = .65                                # Room for slope ticks and axis label.
TITLE_TOP_IN         = .08                                # Title distance from the top of the figure.
CELL_EDGE_COLOR      = "gray"                              # Thin borders separate matrix cells.
CELL_EDGE_WIDTH      = .4                                  # Cell-border width in points.
UNDEFINED_COLOR      = .75                                 # Gray level for cells without a defined distribution.
MIN_COLOR_STRENGTH   = .2                                  # Zero dispersion retains 20% of the median's color.
GUIDE_COLOR          = "gray"                              # Reference-line color.
GUIDE_WIDTH          = 1.5                                 # Reference-line width in points.
DIRECTION_COLOR      = "black"                             # UP/DOWN interface color.
DIRECTION_WIDTH      = 1.5                                 # Interface width in points.
DIRECTION_STYLE      = "--"                                # Dashed interface across known and interpolated segments.
VOLTAGE_TICKS        = (0.0, 0.5, 1.0)                     # Only these voltage values are labeled.
VOLTAGE_FORMAT       = ".1f"                               # Consistent voltage precision.
VOLTAGE_GUIDE        = .5                                  # Horizontal reference voltage.
MINOR_TICK_LENGTH    = 2                                   # Unlabeled slope tick length in points.
NOTE                 = "cell-normalized"                   # Small annotation above the matrix.
NOTE_COLOR           = "gray"                              # Keep the normalization note visually secondary.
NOTE_SIZE            = 9                                   # Note font size in points.
COLORBAR_SIZE        = "7%"                                # Bar width relative to the matrix width.
HUE_PAD              = .12                                 # Gap between matrix and hue bar, in inches.
INTENSITY_PAD        = .65                                 # Gap for the hue bar's percentage labels, in inches.
BAR_LABEL_SIZE       = 12                                  # Inside-label font size in points.
BAR_LABEL_POSITION   = (.5, .025)                          # Bottom-aligned label position within each bar.
HUE_LABEL_COLOR      = "white"                             # Text inside the hue bar.
STRENGTH_LABEL_COLOR = "black"                             # Text inside the intensity bar.
INTENSITY_LABEL      = r"Intensity: $100 \times \sigma / \sigma_{\max}$"  # Render sigma-max as mathematical notation.
INTENSITY_TICKS      = (0, 20, 40, 60, 80, 100)             # Dispersion percentages; color strength starts at 20%.
RELATIVE_CMAP        = colors.LinearSegmentedColormap.from_list("blue_green_red", ["blue", "green", "red"], N=257)  # Preserve blue/green/red median hues.
DIFFERENCE_CMAP      = "RdYlGn"                            # Preserve the deviation color scale.
HUE_LABELS          = {"relative": "Relative median", "difference": "Median difference (%)", "difference signed": "Signed median difference (%)"}  # Labels inside the hue bar.
HUE_LIMITS          = {"relative": (0, 200), "difference": (-200, 200), "difference signed": (-200, 200)}  # Percentage scale limits.
POWER_NOTE          = "time-weighted mean"                # Interpretation of each power cell.
POWER_COLOR_STRENGTH = .6                                  # Full power colors keep 40% whiteness.
POWER_CMAP          = colors.LinearSegmentedColormap.from_list("washed_blue_green_red", [1 + POWER_COLOR_STRENGTH * (np.asarray(colors.to_rgb(color)) - 1) for color in ("blue", "green", "red")], N=257)  # Same hues as RELATIVE_CMAP washed with 40% whiteness.
POWER_LIMITS_UW     = (0, 5)                              # Fixed power color scale in µW, shared by every power matrix.
POWER_LABEL         = "Power (µW)"                         # Single colorbar in physical power units.
POWER_TITLE         = "Mean supply power"                  # Title above the power matrix.
D1_CMAP             = colors.LinearSegmentedColormap.from_list("white_red", ["white", "red"], N=257)  # Logarithmic white-to-red probability scale.
D1_LIMITS           = (1e-6, 1e-1)                         # Probability display floor and red saturation at 0.1.
D1_TICKS            = np.logspace(-6, -1, 6)               # Label each decade of the logarithmic probability scale.
D1_NOTE             = "time-weighted, globally normalized" # D1 is the fraction of total signal time in each cell.
D1_LABEL            = "Probability"                        # Colorbar reports probability mass per cell.
D1_TITLE            = "Input distribution D1"              # Title above the signal probability matrix.


def apply():
    """Apply the shared paper font and line defaults without replacing heatmap colors."""
    paper.apply()


def subplots(shape, colorbars):
    """Fit the canvas to square matrix cells and compact fixed-size text margins."""
    apply()
    bar_fraction = float(COLORBAR_SIZE.rstrip("%")) / 100
    matrix_width = (FIGURE_WIDTH * (RIGHT_MARGIN - LEFT_MARGIN) - HUE_PAD - INTENSITY_PAD) / (1 + 2 * bar_fraction)  # Always the two-colorbar width-figure matrix size.
    left_in      = LEFT_MARGIN * FIGURE_WIDTH                       # Absolute room for the voltage labels.
    outer_in     = (1 - RIGHT_MARGIN) * FIGURE_WIDTH                # Absolute room for the outer colorbar tick labels.
    axes_width   = matrix_width * (1 + colorbars * bar_fraction) + HUE_PAD + (INTENSITY_PAD if colorbars == 2 else 0)  # The appended colorbars are carved out of this allocation.
    fig_width    = left_in + axes_width + outer_in
    height       = matrix_width * shape[0] / shape[1] + TOP_SPACE_IN + BOTTOM_SPACE_IN
    fig, ax      = plt.subplots(figsize=(fig_width, height), layout="none")
    fig.subplots_adjust(left=left_in / fig_width, right=(left_in + axes_width) / fig_width, bottom=BOTTOM_SPACE_IN / height, top=1 - TOP_SPACE_IN / height)
    return fig, ax


def title(fig, text):
    """Place a figure title close to the matrix rather than above unused canvas space."""
    fig.suptitle(text, y=1 - TITLE_TOP_IN / fig.get_figheight())
