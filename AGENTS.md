# Study notes: authoring conventions

- Preserve the Quarto project structure and existing typography. Use the
  colours in `theme/palette.scss`; do not invent new accent colours.
- For mathematical or quantitative figures, use `from theme.plotting import
  render_plot`. Define `draw(ax, colors)` and call `render_plot(draw)` in a
  Python cell with `#| renderings: [light, dark]`. Compute data outside the
  callback, which runs twice. Do not call `plt.show()` or create figures
  inside it. Named colours are orange, blue, green, purple, ochre, teal,
  red, text, muted and grid; prefer the automatic cycle for ordinary lines.
- Use a fenced div `::: {#fig-unique-id .editorial-figure}` around the cell
  and put the caption after it, before the closing `:::`. Add
  `.column-body-outset` only for plots needing extra width. Default to
  `render_plot(draw)`; use `figsize=(8, 4.5)` for a wider plot or choose
  a square aspect ratio when mathematically appropriate.
- Keep the legends clear of plotted data; use direct labels when practical.
  Avoid redundant plot titles and unnecessary colours or decorations.
- For diagrams requiring precision, use reproducible SVG or Matplotlib;
  use image generation only for conceptual illustrations. Provide light
  and dark versions of diagrams if their text or lines require different
  colours. Use transparent backgrounds.
- Use native Quarto callouts (note, tip, important, warning, caution) for
  study guidance. Use the existing custom numbered environments for
  mathematics (`Definition`, `Theorem`, `Lemma`, `Proof`, `Example`,
  `Exercise`, `Solution`, etc.). Ordinary equations and prose stay neutral.
- Use standard Markdown blockquotes for quotations, not ad hoc HTML boxes.
- Keep existing mathematical notation and source attributions intact.
- Preview `notes/misc/theme-test.qmd` to check light/dark styling after
  theme changes. If execution is cached, render with `--cache-refresh`.
