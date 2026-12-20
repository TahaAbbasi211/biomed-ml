# Distribution and attribution

## What ships in v0.2.0

The [MIT license](../LICENSE) applies to the project's software. Keep its copyright and permission notice with copies. Dependencies are resolved separately and retain their own licenses. The release does not bundle a Python runtime, dependency wheels or external databases.

| Download | Contents | Appropriate use |
|---|---|---|
| Python wheel | Library, command-line tools, metadata and MIT license | Install with Python 3.12 or later |
| Python source distribution | Library sources, packaging files, README and license | Rebuild the wheel |
| GitHub source ZIP and TAR | Repository sources, configuration, scripts, tests and research documentation with [archive exclusions](../.gitattributes) | Inspect methods and aggregate findings |
| Full Git clone | Also contains the historical Cleveland example, two demonstration models, notebooks and example images | Run the full test suite and local demos subject to the source terms below |

The GitHub source snapshots omit the data, models and notebooks directories and the historical app, EEG signal and ECG beat images. Some documentation links and tests refer to these checkout-only resources. The demo models have pinned digests but incomplete training provenance. The project makes no independent grant of redistribution rights for those artifacts. Do not load untrusted serialized models.

## Sources and transformations

The studies compute features, estimates and figures from selected records. These results are the authors' analyses. The original providers have not endorsed the models. Consult the linked terms before acquiring, adapting or redistributing any source material.

| Source | Terms and use |
|---|---|
| [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) · A. Janosi, W. Steinbrunn, M. Pfisterer and R. Detrano (1989), [DOI](https://doi.org/10.24432/C52P4X) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Git example is a Cleveland subset in CSV form with a binary target. The exact conversion from original labels is unverified. |
| [Bonn EEG](https://www.upf.edu/web/ntsa/downloads/-/asset_publisher/xvT6E4pczrBw/content/2001-indications-of-nonlinear-deterministic-and-finite-dimensional-structures-in-time-series-of-brain-electrical-activity-dependence-on-recording-regi) · R. G. Andrzejak et al., [Physical Review E 64, 061907 (2001)](https://doi.org/10.1103/PhysRevE.64.061907) | The provider limits the site's resources to research and education and prohibits commercial and military use. Cite the paper when publishing results. The benchmark segments the recordings and extracts features. |
| [MIT-BIH Arrhythmia 1.0.0](https://physionet.org/content/mitdb/1.0.0/) · G. B. Moody and R. G. Mark | [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Beat classification and patient-grouped comparisons. |
| [CHB-MIT Scalp EEG 1.0.0](https://physionet.org/content/chbmit/1.0.0/) · A. Shoeb | [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). EEG window and event analyses. |
| [St Petersburg INCART 1.0.0](https://physionet.org/content/incartdb/1.0.0/) · St. Petersburg Institute of Cardiological Technics | [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Selected lead and excerpts for external ECG evaluation. |
| [Siena Scalp EEG 1.0.0](https://doi.org/10.13026/5d4a-j060) · P. Detti (2020) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected files, reconstructed channels and computed alarm outcomes. |

The PhysioNet studies use the databases linked above under their respective licenses. Credit [Goldberger et al., Circulation (2000)](https://doi.org/10.1161/01.CIR.101.23.e215) and the original investigators. See [dataset references](RESULTS.md#data-and-citation) and the [external protocol](EXTERNAL_PROTOCOL.md) for methods and citations.
