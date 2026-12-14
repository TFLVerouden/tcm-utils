"""Plot styling helpers.

This module provides a bundled Matplotlib style file ("tcm-poster") intended
to match the poster look: thick black spines, outward ticks, large PT Sans
fonts, white axes background, and transparent figure background. The dark 
variant is layered on top of the base poster style so it inherits all unchanged
settings automatically.
"""

from __future__ import annotations
from typing import Any

from typing import Literal

import numpy as np


def data_to_axes_frac(ax, xy: tuple[float, float]) -> tuple[float, float]:
    """Convert (x, y) from data coordinates to axes-fraction coordinates."""

    x_disp, y_disp = ax.transData.transform(xy)
    x_ax, y_ax = ax.transAxes.inverted().transform((x_disp, y_disp))
    return float(x_ax), float(y_ax)


def axes_frac_to_data(ax, xy: tuple[float, float]) -> tuple[float, float]:
    """Convert (x, y) from axes-fraction coordinates to data coordinates."""

    x_disp, y_disp = ax.transAxes.transform(xy)
    x_data, y_data = ax.transData.inverted().transform((x_disp, y_disp))
    return float(x_data), float(y_data)


def use_tcm_poster_style(
    *,
    paper_mode: bool = False,
    dark_mode: bool = False,
    black_white_first: bool = False,
    cvd_friendly: bool = True,
    cvd_style: Literal["adjusted", "tableau-colorblind10"] = "adjusted",
) -> list[str]:
    """Activate the bundled Matplotlib poster style.

    Args:
        paper_mode:
            If True, use the paper mode style.
        dark_mode:
            If True, overlay the dark poster variant on top of the base style.
        cvd_friendly:
            If True, also apply the CVD-friendly Matplotlib color cycle.
        cvd_style:
            Color-cycle preset passed to ``set_cvd_friendly_colors`` when
            ``cvd_friendly`` is enabled.
    """

    import matplotlib.pyplot as plt

    from importlib.resources import files

    pkg_root = files("tcm_utils")
    style_paths = [pkg_root.joinpath("styles", "tcm-poster.mplstyle")]
    if paper_mode:
        style_paths.append(
            pkg_root.joinpath("styles", "tcm-paper.mplstyle")
        )
    if dark_mode:
        style_paths.append(
            pkg_root.joinpath("styles", "tcm-dark.mplstyle")
        )
        first_color = '#ffffff' if black_white_first else None
    else:
        first_color = '#000000' if black_white_first else None
    missing_style_paths = [str(path)
                           for path in style_paths if not path.is_file()]
    if missing_style_paths:
        raise FileNotFoundError(
            "Bundled Matplotlib style file(s) not found: "
            + ", ".join(missing_style_paths)
        )

    # Ensure Matplotlib sees PT Sans italic/bold faces.
    # On macOS the system TTC sometimes exposes only Regular to Matplotlib,
    # so we ship the TTFs and register them at runtime.
    fonts_dir = pkg_root.joinpath("fonts")
    font_paths = []
    for name in [
        "PTSans-Regular.ttf",
        "PTSans-Italic.ttf",
        "PTSans-Bold.ttf",
        "PTSans-BoldItalic.ttf",
    ]:
        p = fonts_dir.joinpath(name)
        if p.is_file():
            font_paths.append(str(p))

    if font_paths:
        register_fonts(font_paths)

    plt.style.use([str(path) for path in style_paths])

    # Keep stroke weights consistent: frame, ticks, and gridlines.
    # (Makes log/log or broken-axis plots look much cleaner.)
    lw = float(plt.rcParams.get("axes.linewidth", 1.0))
    plt.rcParams["grid.linewidth"] = lw
    plt.rcParams["xtick.major.width"] = lw
    plt.rcParams["xtick.minor.width"] = lw
    plt.rcParams["ytick.major.width"] = lw
    plt.rcParams["ytick.minor.width"] = lw

    # In both light and dark modes, keep the area outside axes transparent.
    plt.rcParams["axes.facecolor"] = "black" if dark_mode else "white"
    plt.rcParams["figure.facecolor"] = "none"
    plt.rcParams["figure.edgecolor"] = "none"
    plt.rcParams["savefig.facecolor"] = "none"
    plt.rcParams["savefig.edgecolor"] = "none"

    # IMPORTANT: don't use Matplotlib's global savefig transparency.
    # If savefig.transparent=True, Matplotlib makes BOTH the figure and axes
    # patches transparent during export, which breaks the intended "white axes
    # on transparent figure" look.
    plt.rcParams["savefig.transparent"] = False

    # Slightly larger legends by default
    tick_fs = float(plt.rcParams.get("xtick.labelsize", 3))
    # plt.rcParams["legend.fontsize"] = tick_fs
    # plt.rcParams["legend.title_fontsize"] = tick_fs

    # More compact legend layout by default
    # plt.rcParams["legend.borderaxespad"] = 0.2
    # plt.rcParams["legend.borderpad"] = 0.2
    plt.rcParams["legend.labelspacing"] = 0.25
    plt.rcParams["legend.handlelength"] = 1.2
    plt.rcParams["legend.handletextpad"] = 0.4
    plt.rcParams["legend.columnspacing"] = 0.6

    if cvd_friendly:
        from .cvd_check import set_cvd_friendly_colors

        set_cvd_friendly_colors(
            style=cvd_style, first_color=first_color)

    # Return the current color cycle
    return plt.rcParams.get("axes.prop_cycle").by_key().get("color", None)


def add_label(
    ax,
    text: str,
    *,
    xy: tuple[float, float] = (0.02, 0.95),
    coord_system: Literal["axes", "data"] = "axes",
    ha: str = "left",
    va: str = "top",
    italic: bool = True,
    bold: bool = False,
    fontsize: float | None = None,
    color: str | None = None,
) -> None:
    """Add a text label inside the axes (legend replacement)."""

    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    if fontsize is None:
        # Match tick label size (not axis label size).
        fontsize = float(plt.rcParams.get("xtick.labelsize", 10))

    if color is None:
        color = str(plt.rcParams.get("text.color", "black"))

    # Derive font family from the currently active style (rcParams) so callers
    # don't have to specify the font in multiple places.
    sans_list = plt.rcParams.get("font.sans-serif") or []
    family = sans_list[0] if len(sans_list) > 0 else "sans-serif"
    fp = FontProperties(
        family=family,
        style="italic" if italic else "normal",
        weight="bold" if bold else "normal",
    )

    if coord_system == "axes":
        transform = ax.transAxes
        x, y = xy
    elif coord_system == "data":
        transform = ax.transData
        x, y = xy
    else:
        raise ValueError("coord_system must be 'axes' or 'data'")

    ax.text(
        x,
        y,
        text,
        transform=transform,
        ha=ha,
        va=va,
        fontproperties=fp,
        fontsize=fontsize,
        color=color
    )


# Units that stay upright in a subtitle when they follow a number
SUBTITLE_UNITS = (
    "%", "‰", "ppm", "ppb", "°C", "K", "s", "ms", "µs", "us", "ns", "min", "h",
    "Hz", "kHz", "MHz", "m", "km", "cm", "mm", "µm", "um", "nm", "L", "mL", "µL",
    "Pa", "kPa", "MPa", "bar", "mbar", "g", "kg", "mg", "N", "J", "W", "V", "mV",
    "A", "mA", "°", "rad", "m/s", "L/min", "L/s", "mL/min",
)


def set_title_with_subtitle(
    ax,
    title: str,
    subtitle: str,
    *,
    fontsize: str | float = "small",
    italic: bool = True,
    color: str | None = None,
    **title_kwargs,
) -> None:
    """Set an axes title with a second line in a smaller font below it.

    The subtitle is italic, except numbers, units that follow a number (see
    ``SUBTITLE_UNITS``) and the operators < > = ± ×, which stay upright as in SI
    style. For example, in "131 samples, T < 99.5 %" the words "samples" and "T"
    are italic, and "131", "<", "99.5" and "%" are upright.

    Args:
        title: Main title, drawn with the normal title style.
        subtitle: Second line, centred under the title.
        fontsize: Font size of the subtitle.
        italic: If False, the whole subtitle is upright.
        color: Subtitle colour; defaults to the title colour.
        title_kwargs: Passed on to ``ax.set_title``.
    """

    import re

    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, findfont, get_font
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea

    # The empty second line of the title makes room for the subtitle, so the
    # layout (tight_layout) reserves space for both lines
    ax.set_title(f"{title}\n", **title_kwargs)

    # Split the subtitle into upright and italic pieces. A piece is upright when
    # it is a number, an operator, or a unit right after a number
    units = "|".join(re.escape(unit) for unit in sorted(SUBTITLE_UNITS, key=len, reverse=True))
    upright = re.compile(
        rf"[-+−]?\d+(?:[.,]\d+)?(?:\s?(?:{units})(?![\w/]))?|[<>=±×]")
    pieces: list[tuple[str, bool]] = []
    position = 0
    for match in upright.finditer(subtitle) if italic else ():
        if match.start() > position:
            pieces.append((subtitle[position:match.start()], True))
        pieces.append((match.group(), False))
        position = match.end()
    if position < len(subtitle):
        pieces.append((subtitle[position:], italic))

    # Place the pieces next to each other, centred just above the axes, at the
    # height of the (empty) second title line
    if color is None:
        color = plt.rcParams.get("axes.titlecolor", "auto")
        if color == "auto":
            color = plt.rcParams.get("text.color", "black")
    # Matplotlib does not measure spaces at the ends of a text, so spaces become
    # empty boxes as wide as a space in the subtitle font. The pieces are packed by
    # their ink, without the small side bearings of the letters, so 0.1 em is added
    # to make the gap look like a normal space
    def space_width(is_italic: bool) -> float:
        props = FontProperties(size=fontsize, style="italic" if is_italic else "normal")
        font = get_font(findfont(props))
        font.set_size(props.get_size_in_points(), 72)
        advance = font.load_char(ord(" ")).linearHoriAdvance / 65536
        return advance + 0.1 * props.get_size_in_points()

    boxes = []
    for text, is_italic in pieces:
        for part in re.split(r"(\s+)", text):
            if not part:
                continue
            if part.isspace():
                boxes.append(DrawingArea(len(part) * space_width(is_italic), 0))
            else:
                boxes.append(TextArea(part, textprops={
                    "fontsize": fontsize, "color": color,
                    "style": "italic" if is_italic else "normal"}))
    packed = HPacker(children=boxes, align="baseline", pad=0, sep=0)
    ax.add_artist(AnnotationBbox(
        packed, (0.5, 1), xycoords="axes fraction",
        xybox=(0, plt.rcParams["axes.titlepad"]), boxcoords="offset points",
        box_alignment=(0.5, 0), frameon=False, pad=0, annotation_clip=False))


def set_log_axes(ax, *, x: bool = False, y: bool = False) -> None:
    """Convenience to enable log scaling on axes."""

    if x:
        ax.set_xscale("log")
    if y:
        ax.set_yscale("log")


def register_fonts(font_paths: list[str]) -> None:
    """Register font files with Matplotlib at runtime.

    This is useful on macOS when the system-provided TTC collection exposes only
    the Regular face to Matplotlib (e.g. PT Sans), but you want Italic/Bold.

    Example:
        register_fonts(["/path/to/PTSans-Italic.ttf", "/path/to/PTSans-Bold.ttf"])
    """

    from matplotlib import font_manager as fm

    for p in font_paths:
        fm.fontManager.addfont(p)


def set_grid(
    ax,
    *,
    mode: Literal["none", "horizontal", "vertical", "both"] = "horizontal",
    on: bool = True,
    which: str = "major",
    zorder: float = 0,
    zero_continuous_linestyle: bool = True,
    **grid_kwargs,
) -> None:
    """Grid helper with horizontal/vertical/both modes.

    - horizontal => y-gridlines only
    - vertical   => x-gridlines only
    - both       => both axes
    - none       => no grid

    Gridlines at zero are solid while retaining the grid's color and alpha.
    Always forces gridlines to a low z-order.

    Extra keyword arguments are forwarded to ``ax.grid`` so callers can use
    regular Matplotlib styling options (e.g. color, alpha, linestyle).
    """

    # # If no alpha value is specified in the grid_kwargs, default to 0.5
    # if "alpha" not in grid_kwargs:
    #     grid_kwargs["alpha"] = 0.5

    # If no linestyle is specified in the grid_kwargs, default to dotted
    if "linestyle" not in grid_kwargs:
        grid_kwargs["linestyle"] = ":"

    ax.set_axisbelow(True)

    if mode == "none" or not on:
        ax.grid(False)
    elif mode == "horizontal":
        ax.grid(True, axis="y", which=which, **grid_kwargs)
        ax.grid(False, axis="x")
    elif mode == "vertical":
        ax.grid(True, axis="x", which=which, **grid_kwargs)
        ax.grid(False, axis="y")
    elif mode == "both":
        ax.grid(True, which=which, **grid_kwargs)
    else:
        raise ValueError(
            "mode must be one of: none, horizontal, vertical, both")

    if on and mode != "none":
        grid_axes = []
        if mode in ("vertical", "both"):
            grid_axes.append(ax.xaxis)
        if mode in ("horizontal", "both"):
            grid_axes.append(ax.yaxis)

        for axis in grid_axes:
            if which in ("major", "both"):
                for location, tick in zip(
                    axis.get_majorticklocs(), axis.get_major_ticks()
                ):
                    if location == 0 and zero_continuous_linestyle:
                        tick.gridline.set_linestyle("-")
            if which in ("minor", "both"):
                for location, tick in zip(
                    axis.get_minorticklocs(), axis.get_minor_ticks()
                ):
                    if location == 0 and zero_continuous_linestyle:
                        tick.gridline.set_linestyle("-")

    for gl in ax.get_xgridlines() + ax.get_ygridlines():
        gl.set_zorder(zorder)


def append_unit_to_last_ticklabel(
    ax,
    *,
    axis: Literal["x", "y"] = "x",
    unit: str = "",
    fmt: str = "{x:g}",
    space: bool = True,
) -> None:
    """Append a unit to only the final tick label.

    Note: this snapshots the current ticks; call after setting limits and
    (optional) tick locator.
    """

    from matplotlib.ticker import FixedFormatter, FixedLocator

    def _apply(ticks: list[float], vmin: float, vmax: float, set_locator, set_formatter):
        if not ticks:
            return
        # Append unit to the last tick that is actually visible within limits.
        lo, hi = (vmin, vmax) if vmin <= vmax else (vmax, vmin)
        eps = (hi - lo) * 1e-12 + 1e-12
        visible_idx = [i for i, t in enumerate(
            ticks) if (lo - eps) <= t <= (hi + eps)]
        labels = [fmt.format(x=t) for t in ticks]
        if visible_idx and unit:
            i = visible_idx[-1]
            labels[i] = labels[i] + (" " if space else "") + unit
        set_locator(FixedLocator(ticks))
        set_formatter(FixedFormatter(labels))

    if axis == "x":
        ticks = list(map(float, ax.get_xticks()))
        vmin, vmax = map(float, ax.get_xlim())
        _apply(ticks, vmin, vmax, ax.xaxis.set_major_locator,
               ax.xaxis.set_major_formatter)
        return

    ticks = list(map(float, ax.get_yticks()))
    vmin, vmax = map(float, ax.get_ylim())
    _apply(ticks, vmin, vmax, ax.yaxis.set_major_locator,
           ax.yaxis.set_major_formatter)


def set_ticks_every(ax, *, axis: Literal["x", "y"] = "x", step: float = 1.0) -> None:
    """Set ticks at every 'step' units on the specified axis."""

    from matplotlib.ticker import MultipleLocator

    locator = MultipleLocator(base=step)
    if axis == "x":
        ax.xaxis.set_major_locator(locator)
    else:
        ax.yaxis.set_major_locator(locator)


def add_zoom_inset(
    ax,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    bounds: tuple[float, float, float, float] = (0.08, 0.3, 0.4, 0.4),
    edgecolor: str = "#444444",
    nbins: int = 4,
):
    """Add an inset that zooms in on part of a line plot, and return it.

    The inset shows the lines already drawn on ax (also axhline and axvline
    lines) within xlim and ylim, and the zoomed area is marked on ax with
    lines to the inset, as in the SprayTec obscuration plot. Draw everything
    on ax first; add the inset's own extras (labels, markers) afterwards.

    Args:
        ax: Axes with the lines to zoom in on.
        xlim, ylim: Data range shown in the inset.
        bounds: Inset position and size as (x0, y0, width, height) in
            fractions of ax; the default is left of the middle, low down.
        edgecolor: Colour of the inset frame and the zoom lines.
        nbins: Rough number of ticks per inset axis.
    """

    from matplotlib.ticker import MaxNLocator

    inset = ax.inset_axes(list(bounds))

    # Copy every line with its style. axhline and axvline lines span the axes
    # in axes coordinates along one direction, so they are redrawn as such
    for line in ax.get_lines():
        style = {
            "color": line.get_color(),
            "linestyle": line.get_linestyle(),
            "linewidth": line.get_linewidth(),
            "marker": line.get_marker(),
            "markersize": line.get_markersize(),
            "alpha": line.get_alpha(),
            "zorder": line.get_zorder(),
        }
        transform = line.get_transform()
        if transform == ax.get_yaxis_transform():
            inset.axhline(line.get_ydata()[0], **style)
        elif transform == ax.get_xaxis_transform():
            inset.axvline(line.get_xdata()[0], **style)
        else:
            inset.plot(line.get_xdata(), line.get_ydata(), **style)

    # Zoomed range, small tick labels, the same grid as the main plot
    inset.set_xlim(*xlim)
    inset.set_ylim(*ylim)
    inset.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
    inset.yaxis.set_major_locator(MaxNLocator(nbins=nbins))
    inset.tick_params(labelsize="small")
    set_grid(inset)

    # Mark the zoomed area on the main plot
    ax.indicate_inset_zoom(inset, edgecolor=edgecolor)
    return inset


def add_broken_xaxis_marks(
    fig: Any,
    ax_left: Any,
    ax_right: Any,
    *,
    length_points: float = 12.0,
    linewidth: float | None = None,
    color: str | None = None,
    inset_points: float = 0.0,
    angle_deg: float = 45.0,
) -> None:
    """Draw diagonal break marks between two horizontally adjacent axes.

    Call this after final layout (tight_layout/subplots_adjust), otherwise the
    axes positions move and the marks end up offset.

    Args:
        length_points:
            Full visual length of the diagonal mark in points.
        inset_points:
            Shift marks inward by this many points so they overlap spines.
        angle_deg:
            Mark angle in degrees in *display space* (0 = horizontal, 90 = vertical).
    """

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if linewidth is None:
        linewidth = float(plt.rcParams.get("axes.linewidth", 1.0))

    if color is None:
        color = str(ax_left.spines["right"].get_edgecolor())

    b0 = ax_left.get_position()
    b1 = ax_right.get_position()

    import math

    fig_w_in = float(fig.get_figwidth())
    fig_h_in = float(fig.get_figheight())

    # Shift marks slightly *into* the axes so they cover the spine edge cleanly.
    # inset_points is in points (like Line2D linewidth).
    dx = float(inset_points) / (fig_w_in * 72.0) if fig_w_in > 0 else 0.0

    x_left_edge = float(b0.x1) + dx
    x_right_edge = float(b1.x0) - dx
    y_lo = float(b0.y0)
    y_hi = float(b0.y1)

    # Compute the diagonal deltas so the mark has:
    # - the requested angle in display space
    # - the same visual length for any angle
    fig_w_pt = fig_w_in * 72.0
    fig_h_pt = fig_h_in * 72.0
    half_len_pt = 0.5 * float(length_points)

    theta = math.radians(float(angle_deg))
    dx_mark = (half_len_pt * math.cos(theta) /
               fig_w_pt) if fig_w_pt > 0 else 0.0
    dy_mark = (half_len_pt * math.sin(theta) /
               fig_h_pt) if fig_h_pt > 0 else 0.0

    def _diag(x: float, y: float) -> tuple[list[float], list[float]]:
        return [x - dx_mark, x + dx_mark], [y - dy_mark, y + dy_mark]

    for x in (x_left_edge, x_right_edge):
        for y in (y_lo, y_hi):
            xs, ys = _diag(x, y)
            fig.add_artist(
                Line2D(
                    xs,
                    ys,
                    transform=fig.transFigure,
                    color=color,
                    linewidth=linewidth,
                    clip_on=False,
                    solid_capstyle="projecting",
                )
            )


def raise_axis_frame(ax, *, zorder: float = 20) -> None:
    """Draw frame/ticks above plotted artists without lifting the grid."""

    for spine in ax.spines.values():
        spine.set_zorder(zorder)

    # Raise tick marks (not tick label text).
    for tick in ax.xaxis.get_major_ticks() + ax.xaxis.get_minor_ticks():
        tick.tick1line.set_zorder(zorder + 1)
        tick.tick2line.set_zorder(zorder + 1)
    for tick in ax.yaxis.get_major_ticks() + ax.yaxis.get_minor_ticks():
        tick.tick1line.set_zorder(zorder + 1)
        tick.tick2line.set_zorder(zorder + 1)

    # Re-assert grid at the very bottom (in case something else touched it).
    for gl in ax.get_xgridlines() + ax.get_ygridlines():
        gl.set_zorder(0)


def reorder_legend(
    ax,
    order: list[int] | list[str],
    **legend_kwargs,
) -> None:
    """Reorder legend entries without changing the plotted artists.

    Args:
        ax:
            The axes whose legend to reorder.
        order:
            Either a list of integer indices into the current legend order,
            or a list of label strings specifying the desired order.
            Unlisted entries are appended at the end in their original
            relative order.
        **legend_kwargs:
            Forwarded verbatim to ``ax.legend()``.
    """
    legend = ax.get_legend()
    if legend is not None:
        handles = legend.legend_handles
        labels = [t.get_text() for t in legend.get_texts()]
    else:
        handles, labels = ax.get_legend_handles_labels()
    n = len(handles)
    if not handles:
        return

    if order and isinstance(order[0], str):
        label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
        idx_order = [label_to_idx[o] for o in order if o in label_to_idx]
    else:
        idx_order = [int(i) for i in order if 0 <= int(i) < n]

    # Append unlisted entries at the end (original relative order preserved).
    listed = set(idx_order)
    idx_order += [i for i in range(n) if i not in listed]

    ax.legend(
        [handles[i] for i in idx_order],
        [labels[i] for i in idx_order],
        **legend_kwargs,
    )


def plot_binned_area(
    ax,
    x,
    heights,
    *,
    baseline: float = 0.0,
    color=None,
    alpha: float = 0.25,
    outline: bool = True,
    outline_color=None,
    outline_linewidth: float | None = None,
    zorder_fill: float = 3,
    zorder_outline: float = 4,
    white_underlay: bool = True,
    x_mode: Literal["edges", "centers"] = "edges",
    edge_method: Literal["auto", "linear", "log"] = "auto",
):
    """Plot a continuous filled area using bin edges (no internal bar edges).

    Uses Matplotlib "stairs" so only the outer edge is drawn.

    Args:
        x_edges: Bin edges, length N+1.
        heights: Bin heights, length N.
    """

    x_arr = np.asarray(x, dtype=float)
    heights_arr = np.asarray(heights, dtype=float)
    if x_arr.ndim != 1 or heights_arr.ndim != 1:
        raise ValueError("x (edges or centers) and heights must be 1D")

    if x_mode == "edges":
        x_edges_arr = x_arr
        if len(x_edges_arr) != len(heights_arr) + 1:
            raise ValueError(
                "When x_mode='edges', x must have length len(heights)+1")
    elif x_mode == "centers":
        centers = x_arr
        if len(centers) != len(heights_arr):
            raise ValueError(
                "When x_mode='centers', x must have length len(heights)")
        if len(centers) < 2:
            raise ValueError("Need at least 2 bin centers")
        if not np.all(np.diff(centers) > 0):
            raise ValueError("bin centers must be strictly increasing")

        method = edge_method
        if method == "auto":
            if np.all(centers > 0):
                ratios = centers[1:] / centers[:-1]
                method = "log" if (np.nanmax(ratios) /
                                   np.nanmin(ratios) < 1.15) else "linear"
            else:
                method = "linear"

        if method == "log":
            inner = np.sqrt(centers[:-1] * centers[1:])
            first = centers[0] ** 2 / inner[0]
            last = centers[-1] ** 2 / inner[-1]
            x_edges_arr = np.concatenate([[first], inner, [last]])
        else:
            inner = 0.5 * (centers[:-1] + centers[1:])
            first = centers[0] - (inner[0] - centers[0])
            last = centers[-1] + (centers[-1] - inner[-1])
            x_edges_arr = np.concatenate([[first], inner, [last]])
    else:
        raise ValueError("x_mode must be 'edges' or 'centers'")

    if outline_color is None:
        outline_color = color

    if outline_linewidth is None:
        # Default to current line width (usually > spine width).
        # import matplotlib.pyplot as plt
        outline_linewidth = 2.0

    # Optional underlay to simulate higher-opacity edges while keeping the fill
    # visually "transparent" over a grid.
    if white_underlay:
        ax.stairs(
            heights_arr + baseline,
            x_edges_arr,
            baseline=baseline,
            fill=True,
            facecolor=ax.get_facecolor(),
            edgecolor="none",
            linewidth=0.0,
            zorder=zorder_fill,
        )

    ax.stairs(
        heights_arr + baseline,
        x_edges_arr,
        baseline=baseline,
        fill=True,
        facecolor=color,
        edgecolor="none",
        alpha=alpha,
        linewidth=0.0,
        zorder=zorder_fill + 0.01,
    )

    if outline:
        # Keep outline below axis spines; raise_axis_frame(ax) can place spines above.
        outline_artist = ax.stairs(
            heights_arr + baseline,
            x_edges_arr,
            baseline=baseline,
            fill=False,
            color=outline_color,
            linewidth=outline_linewidth,
            zorder=zorder_outline,
        )
        raise_axis_frame(ax)
        return outline_artist
    raise_axis_frame(ax)

    return None


def max_without_peaks(
    distributions,
    *,
    cutoff: float | None = None,
    single_bin_factor: float | None = 3,
) -> float:
    """Return the largest bin value of binned distributions, leaving out peaks.

    Use it as the top of a y-range that should not be set by a few high bins;
    mark the bins that are cut off with ``annotate_cut_off_bins``. Left out are:

    - bins above ``cutoff`` (None: no limit),
    - single-bin peaks: bins more than ``single_bin_factor`` times as high as both
      neighbours (None: none are left out).

    Args:
        distributions: One or more arrays of values per bin (NaN counts as zero).

    Returns:
        The largest remaining value, or 1.0 if nothing above zero remains.
    """
    if np.ndim(distributions[0]) == 0:
        distributions = [distributions]
    highest = 0.0
    for values in distributions:
        values = np.nan_to_num(np.asarray(values, dtype=float))
        regular = np.ones(len(values), dtype=bool)
        if single_bin_factor is not None:
            neighbours = np.maximum(np.r_[0, values[:-1]], np.r_[values[1:], 0])
            regular &= values <= single_bin_factor * neighbours
        if cutoff is not None:
            regular &= values <= cutoff
        if regular.any():
            highest = max(highest, float(values[regular].max()))
    return highest if highest > 0 else 1.0


def annotate_cut_off_bins(
    ax,
    values,
    bin_edges,
    color,
    *,
    obstacles=None,
    linewidth: float = 0.0,
    horizontal: bool = False,
    inside_color=None,
    side_fontsize: str | float = "small",
) -> None:
    """Mark the bins of a binned curve that stick out of the axes.

    Each bin above the axis limit gets a small arrow in the bin, pointing to the
    edge of the frame, and its value in bold. The value goes beside the peak,
    against the edge of the frame, in ``side_fontsize`` and ``color``: a single
    peak gets it on its low side (left, or below with ``horizontal``), the two bins
    of a double peak each on their outer side. That needs room: no curve of
    ``obstacles`` and no legend under the text. Without room, the value goes in the
    bin under the arrow, as large as fits between the bin's outlines, in
    ``inside_color``.

    Works for linear and logarithmic bin axes. Call it once the axes have their
    final size, limits and legend (the positions are measured in the figure).

    Args:
        values: Values per bin (length N).
        bin_edges: Bin edges (length N + 1).
        color: Colour of the arrows and of the values beside the peaks.
        obstacles: Curves (values per bin, same bins) that the text beside a peak
            must stay clear of; defaults to ``[values]``.
        linewidth: Width of the bin outlines (points), kept clear of a value
            printed in the bin.
        horizontal: The bins run along the y-axis and the values along the x-axis
            (a distribution turned a quarter, e.g. ``stairs(orientation="horizontal")``).
        inside_color: Colour of a value in the bin: one colour, or one per bin
            (e.g. white on dark bars). Defaults to ``color``.
        side_fontsize: Font size of the values beside the peaks.

    Example:
        >>> y_max = max_without_peaks(values, cutoff=45)
        >>> ax.stairs(values, edges); ax.set_ylim(0, 1.05 * y_max)
        >>> annotate_cut_off_bins(ax, values, edges, "C0")
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Bbox

    # ------------------------------------------------------------------
    # Positions in display units (pixels), and what is in the way
    # ------------------------------------------------------------------
    values = np.asarray(values, dtype=float)
    bin_edges = np.asarray(bin_edges, dtype=float)
    obstacles = [values] if obstacles is None else obstacles
    top = ax.get_xlim()[1] if horizontal else ax.get_ylim()[1]
    points_per_pixel = 72 / ax.figure.dpi
    pad_points = 3
    pad = pad_points / points_per_pixel
    renderer = ax.figure.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    legend = ax.get_legend()
    legend_box = legend.get_window_extent(renderer) if legend is not None else None
    bin_axis, value_axis = (1, 0) if horizontal else (0, 1)

    def to_display(positions, axis):
        """Display coordinate (along ``axis``) of data positions along that axis."""
        points = np.ones((len(positions), 2))
        points[:, axis] = positions
        return ax.transData.transform(points)[:, axis]

    def to_data(position, axis):
        """Data position (along ``axis``) of a display coordinate along that axis."""
        point = np.array(ax.transData.transform((1, 1)), dtype=float)
        point[axis] = position
        return ax.transData.inverted().transform(point)[axis]

    edges_px = to_display(bin_edges, bin_axis)
    obstacles_px = [to_display(np.nan_to_num(np.asarray(o, dtype=float)), value_axis)
                    for o in obstacles]
    side_font = FontProperties(size=side_fontsize, weight="bold")
    inside_color = color if inside_color is None else inside_color

    cut = set(np.flatnonzero(np.nan_to_num(values) > top).tolist())
    for i in sorted(cut):
        label = f"{values[i]:.0f}"
        # Centre of the bin halfway between its edges on screen (the geometric
        # centre on a log axis)
        centre = to_data((edges_px[i] + edges_px[i + 1]) / 2, bin_axis)
        in_bin_color = inside_color if isinstance(inside_color, str) else inside_color[i]

        # Font size of a value in the bin: as large as fits between the outlines
        bin_size = abs(edges_px[i + 1] - edges_px[i]) * points_per_pixel
        extents = TextPath((0, 0), label, size=1,
                           prop=FontProperties(weight="bold")).get_extents()
        label_size = extents.height if horizontal else extents.width
        fontsize = min(0.85 * (bin_size - linewidth) / label_size,
                       FontProperties(size="x-small").get_size())
        arrow_length = 1.6 * fontsize

        # ------------------------------------------------------------------
        # Beside the peak: on the low side of a single peak or of the low bin of
        # a pair, on the high side of the high bin of a pair
        # ------------------------------------------------------------------
        side = None
        if i + 1 not in cut:
            side = "high" if i - 1 in cut else "low"
        elif i - 1 not in cut:
            side = "low"
        room = False
        if side is not None:
            # The text box: along the bin axis next to the bin, along the value
            # axis against the edge of the frame
            text_extents = TextPath((0, 0), label, prop=side_font).get_extents()
            along_bins = text_extents.height if horizontal else text_extents.width + 1
            along_values = (text_extents.width + 1 if horizontal
                            else side_font.get_size_in_points())
            along_bins /= points_per_pixel
            along_values /= points_per_pixel
            bin_low, bin_high = sorted((edges_px[i], edges_px[i + 1]))
            bins_span = ((bin_low - pad - along_bins, bin_low - pad) if side == "low"
                         else (bin_high + pad, bin_high + pad + along_bins))
            frame_end = frame.x1 if horizontal else frame.y1
            values_span = (frame_end - pad - along_values, frame_end - pad)
            box = (Bbox.from_extents(values_span[0], bins_span[0], values_span[1], bins_span[1])
                   if horizontal else
                   Bbox.from_extents(bins_span[0], values_span[0], bins_span[1], values_span[1]))

            # Room: inside the frame, clear of the legend, and every curve in the
            # bins under the text stays below it (with a margin for the line width)
            frame_start, frame_stop = ((frame.y0, frame.y1) if horizontal
                                       else (frame.x0, frame.x1))
            room = frame_start <= bins_span[0] and bins_span[1] <= frame_stop
            if room and legend_box is not None:
                room = not box.overlaps(legend_box)
            if room:
                lows = np.minimum(edges_px[:-1], edges_px[1:])
                highs = np.maximum(edges_px[:-1], edges_px[1:])
                under = (lows < bins_span[1]) & (highs > bins_span[0])
                margin = 2 / points_per_pixel
                room = all(np.all(o[under] < values_span[0] - margin) for o in obstacles_px)

        # ------------------------------------------------------------------
        # Draw: the arrow in the bin, and the value beside it or in the bin
        # ------------------------------------------------------------------
        if horizontal:
            bin_xy, bin_coords, arrow_offset = ((1, centre), ax.get_yaxis_transform(),
                                                (-arrow_length, 0))
        else:
            bin_xy, bin_coords, arrow_offset = ((centre, 1), ax.get_xaxis_transform(),
                                                (0, -arrow_length))
        arrow = {"arrowstyle": "-|>", "color": in_bin_color,
                 "linewidth": 0.6, "mutation_scale": fontsize, "shrinkA": 1, "shrinkB": 0}
        if room:
            ax.annotate("", xy=bin_xy, xycoords=bin_coords, xytext=arrow_offset,
                        textcoords="offset points", arrowprops=arrow, zorder=6,
                        annotation_clip=False)
            edge = bin_edges[i] if side == "low" else bin_edges[i + 1]
            if horizontal:
                ax.annotate(label, xy=(1, edge), xycoords=ax.get_yaxis_transform(),
                            xytext=(-pad_points, -pad_points if side == "low" else pad_points),
                            textcoords="offset points", ha="right",
                            va="top" if side == "low" else "bottom",
                            fontproperties=side_font, color=color, zorder=6,
                            annotation_clip=False)
            else:
                ax.annotate(label, xy=(edge, 1), xycoords=ax.get_xaxis_transform(),
                            xytext=(-pad_points if side == "low" else pad_points, -pad_points),
                            textcoords="offset points",
                            ha="right" if side == "low" else "left", va="top",
                            fontproperties=side_font, color=color, zorder=6,
                            annotation_clip=False)
        else:
            ax.annotate(label, xy=bin_xy, xycoords=bin_coords, xytext=arrow_offset,
                        textcoords="offset points",
                        ha="right" if horizontal else "center",
                        va="center_baseline" if horizontal else "top",
                        fontsize=fontsize, fontweight="bold", color=in_bin_color,
                        arrowprops=arrow, zorder=6, annotation_clip=False)
