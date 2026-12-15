# tcm-utils
Twente Cough Machine - utilities

How to install local editable version?
pip install -e ../tcm-utils

## Scientific colormaps

Importing `tcm_utils.scientific_cmaps` sets Matplotlib's default image
colormap to cmcrameri's `batlow` and its categorical version as the axes color
cycle. A plain `import tcm_utils` leaves Matplotlib settings unchanged. Select
another map with a categorical `S` variant using `set_scientific_colormap`; for
example:

```python
from tcm_utils.scientific_cmaps import get_color, set_scientific_colormap

colors = set_scientific_colormap("davos")
line_color = get_color(2)
```

The selected continuous map is used by plots such as `imshow` when no `cmap`
is specified. `get_color` uses zero-based indexing and wraps after the end of
the categorical palette. See cmcrameri's [Extra instructions](https://pypi.org/project/cmcrameri/)
for available map names and their categorical variants. Choosing a valid map
without an `S` variant raises `ValueError`.

## Title with a subtitle

`tcm_utils.plot_style.set_title_with_subtitle` sets an axes title with a second,
smaller line below it, for example to state which data a plot shows:

```python
from tcm_utils.plot_style import set_title_with_subtitle

set_title_with_subtitle(ax, "Average distribution (run 2)", "131 samples, T < 99.5 %")
```

The subtitle is italic, except numbers, units directly after a number (listed in
`SUBTITLE_UNITS`) and the operators `< > = ± ×`, which stay upright as in SI
style. Pass `italic=False` for an upright subtitle, and `fontsize` or `color` to
change its look.

## Cut-off peaks in binned plots

Two helpers in `tcm_utils.plot_style` keep a few high bins from setting the
y-range of a binned plot (a histogram or size distribution), and mark the bins
that are cut off:

```python
from tcm_utils.plot_style import annotate_cut_off_bins, max_without_peaks

y_max = max_without_peaks(values, cutoff=45, single_bin_factor=3)
ax.stairs(values, edges)
ax.set_ylim(0, 1.05 * y_max)
annotate_cut_off_bins(ax, values, edges, "C0")  # after the limits and legend
```

`max_without_peaks` returns the largest bin value of one or more curves, leaving
out bins above `cutoff` and single-bin peaks (bins more than `single_bin_factor`
times as high as both neighbours); pass `None` to skip either rule.
`annotate_cut_off_bins` puts a small arrow in each bin above the axis limit,
pointing out of the frame, and prints its value in bold beside the peak, against
the frame: on the left of a single peak, on the outer sides of a double peak. If a
curve in `obstacles` (default: the curve itself) or the legend is in the way, the
value goes inside the bin instead, as large as fits (`linewidth` is the outline
width to keep clear; `inside_color` can be one colour per bin, e.g. white on dark
bars). With `horizontal=True` it works on a distribution turned a quarter (bins
along the y-axis), with below and above instead of left and right. Linear and log
bin axes both work. Call it once the axes have their final size, limits and
legend.

## Files that are open in Excel

Excel locks a CSV file while it is open, so a script that opens it stops with a
`PermissionError`. `tcm_utils.io_utils.open_with_retry` works like `Path.open`, but
asks to close the file and tries again after ENTER:

```python
from tcm_utils.io_utils import open_with_retry

with open_with_retry(csv_path, "a", newline="", encoding="utf-8") as file:
    csv.writer(file).writerow(row)
```

It waits for the user, so do not use it where the program cannot stop, for example
while a pump is running.

## TIFF video export

`tcm_utils.video_maker.make_video` converts individually numbered grayscale TIFF
frames to an H.264 MP4. FFmpeg must be installed and available on `PATH`.
Frame ranges refer to the trailing number before `.tif`/`.tiff` and include both
endpoints. By default, the output frame rate is the recording rate multiplied by
`time_stretch_s_per_s` (0.002 by default), and every selected frame is retained.
Set `frame_skip_factor` to a positive integer to keep every Nth selected frame;
for example, `frame_skip_factor=4` keeps every fourth frame and divides the
derived output frame rate by four. An explicit `output_frame_rate` remains
fixed, while the reduced frame count shortens the video by the same factor. For
120 fps footage sped up by four times, use `time_stretch_s_per_s=4` and
`frame_skip_factor=4` to encode at 120 fps rather than 480 fps. Likewise,
`output_frame_rate=60` with `frame_skip_factor=4` produces a 60 fps video with
one-quarter as many frames.
Before sequence-wide contrast analysis, the default interactive flow previews
the first selected frame with a timestamp and a quick per-frame contrast
stretch. Set `crop_roi=(y_start, y_end, x_start, x_end)` to crop every frame; the
preview, contrast analysis, and encoded video all use the cropped image. Negative
coordinates count from the corresponding image edge, while a zero end coordinate
means the full extent in that direction. The first numbered TIFF in the folder
is labeled 0; later timestamps retain their offset from it.
Set `recording_frame_rate=0` when each TIFF is a separate experiment with no
time scale. This mode requires `output_frame_rate`; labels use each TIFF's
frame number instead of a timestamp. `time_label_unit` is arbitrary label text
in this mode (for example, `"exp."`). The common time units `"s"`, `"ms"`, and
`"us"` are accepted but produce a warning because there is no time scale. Use
`time_label_location="prefix"` to put the label text before the number (for
example, `exp. 1`); the default `"suffix"` puts it after.
The timestamp uses the bundled PT Sans font by default. Set `label_font_path`
to a `.ttf` or `.otf` file, `label_font_size_px` to its pixel size, and
`label_color` to `"black"`, `"white"`, `"gray"`/`"grey"`, or an integer from 0
(black) to 255 (white). `label_stroke_color` accepts the same values and
defaults to `None`, which disables the stroke. `label_location` accepts
positions such as `"upper left"` and `"lower right"`, or normalized coordinates
from `(0, 0)` at the upper-left margin to `(1, 1)` at the lower-right margin.
Set `show_scale_bar=True` to draw a scale bar and its centered length under it
on every frame. Pass `scale_bar_calibration_path` as a calibration metadata JSON
or calibration image path; omitting it opens the calibration picker, which can
also run calibration on a selected image. The bar's default length is 5 mm.
Configure its physical length, unit (`"m"`, `"cm"`, `"mm"`, `"um"`/`"µm"`, or
`"nm"`), location, and rectangle height with `scale_bar_length`,
`scale_bar_unit`, `scale_bar_location`, and `scale_bar_height_px`. The scale
label shares the timestamp's font, size, color, and stroke settings.
For flow-rate labels and velocity arrows, pass
`tcm_utils.video_analysis.ArrowPainter` as the video `processor`.
`arrow_linewidth_px` controls the arrow stroke (default 1 px), and
`arrow_max_head_width_px` caps the arrowhead's geometric width (default 20 px):
the head grows proportionally with the arrow until it reaches that width, then
stays the same size as the shaft extends. `arrow_opacity` controls transparency
from 0 (transparent) to 1 (opaque), defaulting to 0.8. Flow-rate labels use
two decimal places.
The video is first encoded into `<repo>/.temp` and then moved to `output_path`;
if `output_path` is omitted, a folder picker asks where to save it afterwards.
For example:

```python
from tcm_utils.video_maker import make_video

make_video(
    frames_dir="/path/to/tiff-frames",
    frames_range=(1, 40),
    output_path="/path/to/export/first-40.mp4",
    label_font_size_px=32,
    label_color=220,
    label_stroke_color="black",
    label_location="upper right",
    crop_roi=(59, -59, 0, 0),
    show_scale_bar=True,
    scale_bar_calibration_path="/path/to/calibration_metadata.json",
    scale_bar_length=5,
    scale_bar_unit="mm",
    scale_bar_location="lower right",
)
```
