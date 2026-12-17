# Spotter freight rate prediction

The pipeline estimates `posted_rate` in US dollars, compares chronological validation folds, evaluates the frozen selection on October, and exports two prediction files. The original assessment scorer checks the submission contract and renders the December scenario.

## Inputs

Use the original assessment files and place them in `data/`. The dataset is excluded from Git.

| Default path | Contents |
|---|---|
| `data/train_test.csv` | 48,000 labeled loads, January to October 2025 |
| `data/validation.csv` | 12,000 unlabeled loads, November to December 2025 |
| `data/validation_predictions_template.csv` | Required load IDs and row order |
| `data/december_chart_inputs.csv` | 31 days on the fixed Lexington to Fort Wayne scenario |

The pipeline accepts the supplied hyphenated filenames and corresponding `(1)` downloads. Use `--data-dir` for a different input folder or `--train` to override just the training file.

## Set up in Windows PowerShell

Use 64-bit CPython 3.11. Use the regular Python installer or `py.exe` launcher if the shell's `python` points to an MSYS2 interpreter without pip.

```powershell
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

`requirements.txt` includes CatBoost, the original scorer dependencies and ReportLab. In the local assessment run, PyPI was unreachable and CatBoost was absent. The verified run used a project virtual environment with the locally installed libraries and the explicit LightGBM backend. To reproduce it in a fresh environment, install `requirements-fallback.txt` in place of `requirements.txt`. That file records the tested direct package versions with Python 3.11.0. Use CatBoost when its dependency is available.

## Run the workflow

Run these commands in order from the repository root. Stop if a command fails.

```powershell
& $python baseline.py
& $python spotter.py compare
& $python spotter.py holdout
& $python spotter.py predict
& $python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
& $python make_report.py
```

To reproduce the locally verified LightGBM run, use `& $python spotter.py compare --backend lightgbm` in the comparison step. Holdout and predict read the backend and settings frozen in `results/model_selection.json`. The comparison includes the equipment median and reduced, full without quote, and full with quote configurations. The quote candidate is diagnostic because the signal's pre-prediction provenance is unverified.

For a separate CatBoost comparison without overwriting a saved LightGBM run, use these commands after installing CatBoost.

```powershell
& $python spotter.py compare --results-dir results_catboost
& $python spotter.py holdout --results-dir results_catboost
& $python spotter.py predict --results-dir results_catboost --artifacts-dir results_catboost
& $python score.py --predictions results_catboost/validation_predictions.csv --december-predictions results_catboost/december_predictions.csv --output-dir scorer_results_catboost
& $python make_report.py --results-dir results_catboost --chart scorer_results_catboost/candidate_december.png --output spotter_freight_rate_report_catboost.pdf --loom loom_outline_catboost.md
```

## Validation design

| Train | Evaluate | Training rows | Evaluation rows |
|---|---|---:|---:|
| January to July | August | 33,718 | 4,759 |
| January to August | September | 38,477 | 4,670 |
| January to September | October holdout | 43,147 | 4,853 |

The baseline uses the training median rate per mile by equipment with the overall training median for unseen equipment. Blank and non-positive weights become missing. Numeric missing values, including market index when used, stay missing for tree handling. CatBoost uses native categorical features. The fallback fits category levels inside each training fold. The reduced model uses only pickup, delivery, equipment, distance, weight and weekday derived from date. The full model adds coordinates and market index. The diagnostic variant adds quote signal. IDs and targets never enter model inputs.

Settings are fixed at seed 42 and 500 boosting iterations. The eligible submission model with the lowest mean August and September MAE wins, with mean RMSE as the tiebreaker. The chart uses the reduced feature model to match the fixed inputs. October is scored only after freezing the configuration. The selected models are refit on all 48,000 labeled rows for predictions.

## Deliverables

| Output | Content |
|---|---|
| `baseline_results.csv` | Equipment median benchmark |
| `results/model_comparison.csv` | Model results by development fold, including date ranges, counts, MAE and RMSE |
| `results/model_selection.json` | Frozen settings, dependency versions and input/code fingerprints |
| `results/october_holdout.csv`, `results/october_segments.csv` | Local October holdout accuracy and segment errors |
| `results/data_audit.json` | Data quality, feature coverage and prediction checks |
| `validation_predictions.csv` | 12,000 positive rates in template ID order |
| `december_predictions.csv` | All 31 original scenario rows with rates |
| `scorer_results/candidate_december.png` | Original scorer chart |
| `spotter_freight_rate_report.pdf` | Method, actual local metrics and the chart |
| `loom_outline.md` | Camera-on outline to record and share separately |

Submit the repository URL with reviewer access, the submission CSV, the report, and the recorded Loom URL. The scorer validates the file formats and scenario inputs. Spotter calculates final accuracy on the unlabeled validation set.
