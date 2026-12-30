# PM7 reports

Open the [published notebook](https://i3ai.github.io/pattern-machine-7/) or open ../index.html directly in a browser. For offline use, clone with Git LFS installed. Run `git lfs pull` if a large report contains only a pointer. The offline figures use the data embedded in each page.

## Publishing

Pushing to `main` runs the GitHub Pages workflow. Commit the index, each finished report, its source files and its summary statistics together. Use Git LFS for HTML files over 100 MiB. Raw run outputs and release archives stay local.

The workflow builds a separate static site in `_site`. It embeds small datasets, compresses the largest ones and loads other plot data from the public repository at the deployed commit. Use **Report data (JSON)** to download the data displayed in a report. Some reports display a subset of the original results. The site replaces archive links with links to experiment source.

## Rebuilding offline reports

The report builder needs the original local result files. A fresh clone includes the finished reports. Regenerate or restore the raw files before rebuilding the reports or following their offline links to raw results and release archives.

Build from the repository root using Python 3 with Markdown 3.7 installed.

    python3 -m pip install Markdown==3.7
    python3 reports/build.py
    node experiments/001/check-report.cjs

Every numbered experiment directory must include PROTOCOL.md, results.json (a list of runs), run.py, report.json, report.html.in and report.js. Follow the examples in 001. Provide an illustrated interactive explanation specific to that experiment, include the five sections in order with IDs objectives, setup, results, lessons and next, show assumptions, failures and sample counts, and distinguish schematic illustrations from model outputs.

The builder discovers experiments and links their report.html pages from index.html. The preview section in report.json specifies row filters and paths for mean fractions. Extra JSON files listed under data are embedded alongside DATA.rows. The builder uses trusted local HTML and JavaScript. Do not edit generated pages directly.

Experiment 001 also includes models.json. To regenerate it with the original training environment run VECLIB_MAXIMUM_THREADS=1 python3 -B experiments/001/export.py. The export checks that the replay matches results.json before saving the demo. Rebuild the reports afterwards.

Each report must include id="architecture" with a diagram of all systems and id="examples" with actual held-out inputs and model outputs. Explain what the learner sees, how information is transformed, what the learner is asked to produce and what the correct answer is. Include all trained alternatives. Identify where any engineered information enters. Use saved predictions or verify a replay, never substitute an illustrative prediction. Experiments 001–008 use shared panels from architecture.py. To re-export examples for 002–006 or 008, use the experiment environment with NumPy 2.5.5 and run python3 -B reports/export_examples.py 002 003 004 005 006 008. Verify after building with node reports/check.cjs and node experiments/001/check-report.cjs.
