# Pattern Machine 7

**[Explore the interactive research notebook](https://i3ai.github.io/pattern-machine-7/)**

Which details of an experience can a learner forget and still predict what happens next? Pattern Machine 7 tests whether a network can discover this for itself, using the same learning mechanism at different time scales.

Consider a cart on a track. You see it move after one push. Can you predict where it will stop after a stronger push, even if you have never seen a cart with that paint pattern? The first experiment asks whether a learner can keep what it needs to predict motion while ignoring the paint. Later experiments ask whether learned predictions can guide actions.

## Try a report

| Experiment | What to explore |
| --- | --- |
| [001 · Cart motion](https://i3ai.github.io/pattern-machine-7/experiments/001/report.html) | Change the push and the surface pattern. Compare the predicted position with the actual stop. |
| [581 · Partly hidden digits](https://i3ai.github.io/pattern-machine-7/experiments/581/report.html) | See when a sequence helps recover missing strokes and what happens when the sequence breaks. |
| [889 · Choosing a command](https://i3ai.github.io/pattern-machine-7/experiments/889/report.html) | Compare choices for unfamiliar goals and see when a simple group average is competitive. |

Read the [founding guide](GUIDE.md) for the hypotheses. The [evidence ledger](EVIDENCE.md) records the results, failed tests, alternative explanations and decisions that shaped each follow-up.

## Read offline

The full notebook is several gigabytes. To browse individual reports without downloading everything, use the website. To keep a local copy, install Git LFS and run the following commands.

```sh
git lfs install
git clone https://github.com/i3AI/pattern-machine-7.git
cd pattern-machine-7
git lfs pull
```

Open `index.html` in a browser. The offline reports include the plot data and work without a server.

## Inspect the experiments

Each numbered [experiment](experiments/) includes a protocol, code, a summary and a report. Start with the [cart protocol](experiments/001/PROTOCOL.md) and [training code](experiments/001/run.py). The [shared implementation](pm7/) preserves versions of the learning mechanism.

The website offers **Report data (JSON)** for the measurements used in a report. Raw run outputs, NumPy arrays and release archives stay outside Git. Some experiments depend on outputs from earlier runs. See the [report guide](reports/README.md) before rebuilding.

## License

[MIT](LICENSE) © 2026 Amol Kelkar.
