# Machine Learning Notes

My personal notes covering **Machine Learning, Data Science, Optimisation & Scientific ML**.

## Preview the site

The light and dark styles come from the private [quarto-theme repository](https://github.com/sfanzon/quarto-theme), checked out here as the `theme/` Git submodule. Your GitHub account needs read access to it.

From the `ml-notes` directory, initialise the theme at the version recorded by this project and start Quarto:

```sh
git submodule update --init theme
conda activate ml
quarto preview
```

For a fresh clone, use `git clone --recurse-submodules https://github.com/sfanzon/ml-notes.git`.

## Edit the shared theme

Use the separate Desktop checkout for theme edits. If you don’t have it yet, run `git clone https://github.com/sfanzon/quarto-theme.git ~/Desktop/quarto-theme`.

```sh
cd ~/Desktop/quarto-theme
conda activate ml
quarto preview
```

The theme site opens on **Theme test**. Edit the SCSS or Matplotlib files in that checkout, review both modes, then commit and push there. The test page in these notes, `notes/misc/theme-test.qmd`, includes the same examples from the theme repository.

## Update these notes to the latest theme

After pushing the theme change, update the submodule from the `ml-notes` directory:

```sh
git submodule update --init --remote theme
quarto render
```

Check both modes, then commit the updated `theme` reference and any regenerated files under `docs/`. Each project records its own theme commit, so other sites adopt the change when their references are updated and their pages are rebuilt.

If Matplotlib styles changed, rerender each affected page with execution and a cache refresh before committing. This regenerates its SVGs even when the page source is unchanged:

```sh
quarto render index.qmd --execute --cache-refresh
quarto render notes/books/godoy/chapter-01.qmd --execute --cache-refresh
quarto render notes/misc/theme-test.qmd --execute --cache-refresh
```
