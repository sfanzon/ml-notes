import re
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import SVG, display


THEME_DIR = Path(__file__).resolve().parent
ACCENTS = ("orange", "blue", "green", "purple", "ochre", "teal", "red")


def read_palette():
    """Read the literal hex colors declared in the shared SCSS palette."""
    source = (THEME_DIR / "palette.scss").read_text(encoding="utf-8")
    colors = re.findall(r"^\$palette-([\w-]+):\s*(#[0-9A-Fa-f]{6});", source, re.MULTILINE)
    return dict(colors)


def render_plot(draw, *, figsize=(8, 4.5), nrows=1, ncols=1, light_colors=None):
    """Call draw(ax, colors) and display a transparent SVG per Quarto theme.

    Set `renderings: [light, dark]` on the Quarto cell. The callback runs
    once per theme and receives the axes returned by Matplotlib's subplots.
    Pass `light_colors` to override named colors in the light-mode callback.
    """
    for mode in ("light", "dark"):
        with plt.style.context(THEME_DIR / f"plot-{mode}.mplstyle"):
            cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
            colors = dict(zip(ACCENTS, cycle))
            colors.update(
                text=plt.rcParams["text.color"],
                muted=plt.rcParams["axes.edgecolor"],
                grid=plt.rcParams["grid.color"],
            )
            if mode == "light" and light_colors:
                colors.update(light_colors)
            fig, ax = plt.subplots(nrows, ncols, figsize=figsize)
            try:
                draw(ax, colors)
                with StringIO() as buffer:
                    fig.savefig(buffer, format="svg", transparent=True)
                    display(SVG(data=buffer.getvalue()))
            finally:
                plt.close(fig)
