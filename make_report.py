"""Build the assessment PDF and camera-on Loom outline from verified local outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from spotter import file_digest


NAVY = colors.HexColor("#153047")
TEAL = colors.HexColor("#00645E")
INK = colors.HexColor("#23394A")
PALE = colors.HexColor("#EEF5F7")
GRAY = colors.HexColor("#455A69")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dollars(number: float) -> str:
    return f"${number:,.2f}"


def model_names(backend: str) -> dict[str, str]:
    name = "CatBoost" if backend == "catboost" else "LightGBM"
    return {"baseline": "Equipment median", "reduced": f"{name}, reduced",
            "no_quote": f"{name}, full, no quote", "with_quote": f"{name}, full, with quote"}


def append_table(story: list, cells: list[list[str]], widths: list[int]) -> None:
    table = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#CFDFE4")),
    ]))
    story.append(table)


def footer(canvas, doc) -> None:
    canvas.setStrokeColor(colors.HexColor("#CFDFE4"))
    canvas.line(52, 44, 560, 44)
    canvas.setFillColor(GRAY)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(52, 30, "Spotter Freight Rate Prediction  |  Assessment report")
    canvas.drawRightString(560, 30, f"{doc.page}")


def make_pdf(results: Path, chart_path: Path, output: Path) -> None:
    selection_path = results / "model_selection.json"
    config = read_json(selection_path)
    holdout_run = read_json(results / "holdout_run.json")
    if holdout_run["selection_sha256"] != file_digest(selection_path):
        raise ValueError("October results do not belong to the recorded selection")
    audit = read_json(results / "data_audit.json")
    dev = read_json(results / "development_audit.json")
    comparison = pd.read_csv(results / "model_comparison.csv")
    october = pd.read_csv(results / "october_holdout.csv")
    names = model_names(config["backend"])
    training = audit["train"]
    validation = audit["validation"]
    submission = config["submission"]
    chart = config["chart"]
    mean = config["development_means"]
    holdout = october.set_index("model").loc[submission]

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Kicker", fontName="Helvetica-Bold", textColor=TEAL,
                              fontSize=9, leading=12, spaceAfter=9))
    styles.add(ParagraphStyle("ReportTitle", fontName="Helvetica-Bold", textColor=NAVY,
                              fontSize=25, leading=30, spaceAfter=12))
    styles.add(ParagraphStyle("Section", fontName="Helvetica-Bold", textColor=NAVY,
                              fontSize=13, leading=16, spaceBefore=14, spaceAfter=6))
    styles.add(ParagraphStyle("ReportBody", fontName="Helvetica", textColor=INK,
                              fontSize=10, leading=14, spaceAfter=8))
    styles.add(ParagraphStyle("Footnote", parent=styles["ReportBody"], fontSize=9,
                              leading=12, textColor=GRAY))
    story = []

    def copy(text: str, style: str = "ReportBody") -> None:
        story.append(Paragraph(escape(text), styles[style]))

    copy("SPOTTER / FREIGHT RATE PREDICTION", "Kicker")
    copy("Predicting posted freight rates", "ReportTitle")
    copy("Estimate the posted rate in US dollars using historical load characteristics. "
         "The submission covers 12,000 unlabeled loads. The December chart shows a separate, fixed-lane scenario.")
    if config["backend"] == "lightgbm":
        copy("Execution scope", "Section")
        copy("This report records the locally executed LightGBM fallback. CatBoost was unavailable because "
             "the execution environment could not reach PyPI. The reproducible CatBoost path is included "
             "in the project. CatBoost scores are pending.")
    copy("Data and quality checks", "Section")
    append_table(story, [
        ["Dataset", "Rows", "First date", "Last date"],
        ["Labeled development and holdout", f"{training['loads']:,}", training["start"], training["end"]],
        ["Unlabeled submission", f"{validation['loads']:,}", validation["start"], validation["end"]],
    ], [220, 72, 108, 108])
    story.append(Spacer(1, 8))
    copy(f"Weights were blank on {training['missing']['weight']:,} labeled rows and {validation['missing']['weight']:,} "
         f"submission rows. Another {training['nonpositive_weights']:,} and {validation['nonpositive_weights']:,}, "
         "respectively, were zero or negative. The pipeline maps those values to missing and keeps the loads. "
         f"The full feature set also passes {training['missing']['market_index']:,} blank training market indices "
         f"and {validation['missing']['market_index']:,} blank submission market indices as missing.")
    rates = training["rates"]
    copy(f"Posted rates ranged from {dollars(rates['min'])} to {dollars(rates['max'])}. The median was "
         f"{dollars(rates['median'])} and the 99th percentile was {dollars(rates['p99'])}. "
         "All rates and distances were finite and positive. Positive target outliers were retained so local "
         "scores reflect all loads. RMSE is particularly sensitive to their errors.")
    coverage = audit["category_coverage"]
    copy(f"Training covered {training['unique_categories']['pickup']} pickup cities, "
         f"{training['unique_categories']['delivery']} delivery cities, "
         f"{training['unique_categories']['equipment']} equipment types and {training['unique_lanes']:,} "
         f"directed lanes. The final input has {coverage['lane']:,} loads on unseen directed lanes and "
         f"{coverage['equipment']:,} loads with unseen equipment.")
    copy("Chronological evaluation", "Section")
    split_rows = [["Purpose", "Training dates", "Train", "Evaluation dates", "Evaluate"]]
    for label, row in zip(("Development 1", "Development 2", "October holdout"),
                          pd.concat([comparison[comparison["model"].eq("baseline")],
                                     october[october["model"].eq("baseline")]]).itertuples(index=False), strict=True):
        fit = f"{row.training_start[5:]} to {row.training_end[5:]}"
        test = f"{row.evaluation_start[5:]} to {row.evaluation_end[5:]}"
        split_rows.append([label, fit, f"{row.train_loads:,}", test, f"{row.test_loads:,}"])
    append_table(story, split_rows, [119, 112, 67, 119, 91])
    story.append(Spacer(1, 6))
    copy("All split dates are in 2025 (MM-DD). The two development folds determined the model choice. "
         "October was evaluated after the configuration was frozen.", "Footnote")

    story.append(PageBreak())
    copy("LOCAL BACKTEST", "Kicker")
    copy("Model comparison", "ReportTitle")
    copy("The equipment median baseline scales the training median dollars per mile by load distance, "
         "with the overall training median for unseen equipment. Tree candidates use pickup, delivery, "
         "distance, equipment, weight and weekday. Full candidates add coordinates and the market index, "
         "with a separate quote-signal candidate for diagnostics. Load IDs are join keys.")
    copy("August and September results", "Section")
    rows = [["Model", "Aug MAE", "Aug RMSE", "Sep MAE", "Sep RMSE"]]
    for variant, label in names.items():
        scores = comparison[comparison["model"].eq(variant)].sort_values("evaluation_start")
        rows.append([label, *[dollars(metric) for record in scores.itertuples(index=False)
                              for metric in (record.mae_usd, record.rmse_usd)]])
    append_table(story, rows, [188, 80, 80, 80, 80])
    story.append(Spacer(1, 8))
    aug, sep = comparison.loc[comparison["model"].eq(submission), "mae_usd"]
    copy(f"The chosen submission model is {names[submission]} with mean fold MAE of "
         f"{dollars(mean[submission]['mae_usd'])} versus {dollars(mean['baseline']['mae_usd'])} for the baseline. "
         f"Its MAE was {dollars(aug)} in August and {dollars(sep)} in September. "
         "Selection prioritized the mean of the two monthly MAEs, with RMSE as the tiebreaker.")
    proxy = dev["train"]["quote_proxy_mae"]
    copy(f"The full candidate averaged {dollars(mean['no_quote']['mae_usd'])} MAE without the quote "
         f"signal and {dollars(mean['with_quote']['mae_usd'])} with it. As a separate diagnostic, "
         f"distance times quote_signal had {dollars(proxy['2025-08'])} MAE in August and "
         f"{dollars(proxy['2025-09'])} in September. The signal appears in the unlabeled CSV, but its upstream "
         "provenance and timing are undocumented. It was excluded from submission selection.")
    copy("Final local evaluation on October", "Section")
    rows = [["Model", "Role", "MAE", "RMSE", "Mean error"]]
    for row in october.itertuples(index=False):
        role = row.role.replace("+", " / ")
        rows.append([names[row.model], role, dollars(row.mae_usd), dollars(row.rmse_usd),
                     dollars(row.mean_error_usd)])
    append_table(story, rows, [174, 109, 75, 75, 75])
    story.append(Spacer(1, 8))
    october_baseline = october.set_index("model").loc["baseline", "mae_usd"]
    change = (holdout["mae_usd"] / october_baseline - 1) * 100
    direction = "lower" if change <= 0 else "higher"
    copy(f"The 4,853-load October holdout gave the submission model {dollars(holdout['mae_usd'])} MAE, "
         f"{abs(change):.1f}% {direction} than the baseline. Mean error is prediction "
         "minus posted rate. These scores describe the labeled October loads. November and December "
         "submission accuracy will be calculated by Spotter.")

    story.append(PageBreak())
    copy("FIXED-LANE SCENARIO", "Kicker")
    copy("December rate predictions", "ReportTitle")
    copy(f"The {names[chart]} chart model uses only fields that can be computed from the supplied "
         "scenario. The lane stays Lexington to Fort Wayne, 360 miles, Dry Van and 32,000 lb. "
         "Only the date varies, so a weekday-only calendar representation can repeat its pattern weekly.")
    width, height = ImageReader(str(chart_path)).getSize()
    story.append(Image(str(chart_path), width=508, height=508 * height / width, hAlign="LEFT"))
    story.append(Spacer(1, 8))
    copy(f"Original scorer chart. The 31 predicted rates range from {dollars(audit['december_min_usd'])} "
         f"to {dollars(audit['december_max_usd'])}. The submission and chart models were refit using the "
         f"frozen settings on all {training['loads']:,} labeled loads. The scorer accepted the file "
         "formats and fixed scenario inputs.", "Footnote")
    copy("Reproduce the run", "Section")
    compare_cmd = "python spotter.py compare"
    if config["backend"] == "lightgbm":
        compare_cmd += " --backend lightgbm"
    copy(compare_cmd)
    copy("python spotter.py holdout")
    copy("python spotter.py predict")
    copy("Run score.py with validation_predictions.csv and december_predictions.csv, then run "
         "python make_report.py. See the README for complete PowerShell commands.")
    runtime = config["versions"]
    packages = ("python", "pandas", "numpy", config["backend"], "matplotlib", "reportlab")
    copy("Tested versions " + ", ".join(f"{name} {runtime[name]}" for name in packages) + ".", "Footnote")

    doc = SimpleDocTemplate(str(output), pagesize=letter, rightMargin=46, leftMargin=46,
                            topMargin=44, bottomMargin=55, title="Spotter Freight Rate Prediction",
                            author="Spotter Freight Rate Prediction Assessment")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def make_loom(results: Path, output: Path) -> None:
    config = read_json(results / "model_selection.json")
    train = read_json(results / "data_audit.json")["train"]
    scores = pd.read_csv(results / "model_comparison.csv")
    october = pd.read_csv(results / "october_holdout.csv").set_index("model")
    variant = config["submission"]
    name = model_names(config["backend"])[variant]
    aug, sep = scores.loc[scores["model"].eq(variant), "mae_usd"]
    fallback = (" Mention that CatBoost could not be installed here and that these are verified LightGBM results."
                if config["backend"] == "lightgbm" else "")
    text = f"""# Camera-on Loom outline

Aim for 2 minutes 35 seconds. Keep the camera on and share the assessment folder.

- **0:00-0:30 | Goal and data.** Introduce posted-rate prediction. Show the 48,000 labeled loads and 12,000
  unseen submission loads. Explain that {train['missing']['weight'] + train['nonpositive_weights']:,} training
  weights were blank or non-positive and were passed as missing. Mention the rate tail up to
  {dollars(train['rates']['max'])} and why you retained those rows.
- **0:30-1:15 | Chronological model choice.** Show `results/model_comparison.csv`. Train through July for
  August and through August for September. Explain the equipment median baseline. The chosen {name}
  scored {dollars(aug)} and {dollars(sep)} MAE against $241.11 and $227.32 for the baseline.
  Explain why the quote feature remained diagnostic.{fallback}
- **1:15-2:00 | Code walkthrough.** In `spotter.py`, show shared feature preparation, the frozen choice,
  all-data refit, and the one-to-one template join. Show the December input and explain that it lacks the
  fields required by the full feature set.
- **2:00-2:35 | Holdout and submission.** Show the October MAE of
  {dollars(october.loc[variant, 'mae_usd'])} and RMSE of {dollars(october.loc[variant, 'rmse_usd'])}
  across 4,853 loads. Show the scorer-generated chart and point to the 12,000-row submission CSV.
  Spotter will calculate the final validation accuracy.

Loom URL pending recording.
"""
    output.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--chart", type=Path, default=Path("scorer_results/candidate_december.png"))
    parser.add_argument("--output", type=Path, default=Path("spotter_freight_rate_report.pdf"))
    parser.add_argument("--loom", type=Path, default=Path("loom_outline.md"))
    args = parser.parse_args()
    make_pdf(args.results_dir, args.chart, args.output)
    make_loom(args.results_dir, args.loom)
    print(f"Wrote {args.output} and {args.loom}")


if __name__ == "__main__":
    main()
