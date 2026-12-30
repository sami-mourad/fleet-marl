# Fleet MARL licensing and provenance

## Original software

Copyright (c) 2026 sami-mourad. The [MIT license](LICENSE) covers original Fleet MARL software and its accompanying software documentation to the extent owned by the author. This includes original Python, tests, scripts, notebook code and offline viewer code. Keep the copyright and permission notice with copies or substantial portions of that software.

The [scalar replay](controls/transport/) and [team replay](controls/team/) fixtures retain four Python and test files from the author's Repro-runtime project. The grant covers the author's contributions included here. It makes no change to the separate project. Historical control timings are excluded from this pilot.

## Simulators and modifications

- The [POGEMA subset](snapshot/) comes from [Cognitive-AI-Systems/pogema at 4e90035](https://github.com/Cognitive-AI-Systems/pogema/tree/4e900354fa63796363db820174781d526a714680). Preserve the [upstream MIT notice](snapshot/pogema-LICENSE). The simulator reports version 2.0.0a. The control suite checks the Git blob IDs in [blobs.json](snapshot/blobs.json).
- The [HFO probe](docs/hfo.md) uses three [pinned trees](controls/hfo/sources.json). The [patch](controls/hfo/pinned.patch) spans HFO under [its MIT license](controls/hfo/HFO-LICENSE) and two GNU LGPL dependencies. Keep the [file-by-file modification notice](controls/hfo/NOTICE.md), [LGPL v3](controls/hfo/licenses/LGPL-3.0.txt) and [GPL v3](controls/hfo/licenses/GPL-3.0.txt) with it. The separate notice identifies the version choices for librcsc and rcssserver. Native binaries, upstream archives and system packages are local build inputs or products.
- Upstream software, configuration text, log banners and other third-party material retain their applicable terms.

## Evidence and attribution

This software license makes no separate grant for trained weights, recordings, datasets, measurements, or standalone plots and tables. See the [release inventory](docs/distribution.md) for which files accompany this version. Keep the provenance of any material you reuse.

The original runner implements monotone value decomposition based on [QMIX](https://proceedings.mlr.press/v80/rashid18a.html) and uses [POGEMA](https://arxiv.org/abs/2407.14931) with custom layouts, rewards and scenario splits. Direct comparison to published scores requires matching the evaluation protocol.
