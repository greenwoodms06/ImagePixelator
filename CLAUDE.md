# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

ImagePixelator is a single-file Python utility that pixelates an image into a row/column grid, optionally overlays grid lines, and reduces the palette to a fixed number of colors via KMeans clustering. The entire implementation lives in `src/main.py`.

## Running

There is no build system, `requirements.txt`, test suite, or linter configured. Dependencies (`Pillow`, `scikit-learn`, `numpy`) must be installed manually, e.g.:

```
pip install Pillow scikit-learn numpy
```

The script uses **relative paths** (`../resources/...` for input, `../temp/` for output), so it must be run from inside `src/`:

```
cd src && python main.py
```

Parameters (input image, `rows`, `columns`, `grid_color`, `max_colors`, output path) are hard-coded in the `if __name__ == "__main__":` block at the bottom of `src/main.py` — edit that block to change behavior. A commented-out interactive CLI exists below it; the hard-coded block is the active entry point. `temp/` is gitignored.

## Architecture

`pixelate_image()` in `src/main.py` is a two-pass pipeline, and editing it requires understanding how the passes hand off:

1. **Block pass.** The input is resized so `width/columns` and `height/rows` divide evenly, then each block is scanned. For each block a representative color is chosen: the most-frequent color from `Image.getcolors()` when that returns a small palette, otherwise a manual average over pixels (the fallback exists because `getcolors()` returns `None` past a pixel-count threshold). Every block's color is appended to `block_colors_list` in row-major order (`index = i * columns + j`) — that ordering is how the second pass looks colors back up.
2. **Palette reduction pass.** If `max_colors > 0` and the block pass produced more unique colors than that, KMeans clusters the unique colors (normalized to 0–1) into `max_colors` centroids. A `color_map` dict is built by squared Euclidean distance from each original unique color to the nearest centroid. A brand-new `Image` is then painted block-by-block using `color_map`, and the grid is re-drawn on this new image. The function `return`s early from inside this branch — the first-pass image is discarded when reduction runs.

Grid lines are drawn with `ImageDraw` inside each block (at `right-1` / `lower-1`, skipping the last row/column) rather than as a separate overlay, so they must be redrawn in the reduction branch; any change to grid rendering has to be made in both places.

`create_directory()` is a small helper used only to ensure `../temp/` exists before writing.
