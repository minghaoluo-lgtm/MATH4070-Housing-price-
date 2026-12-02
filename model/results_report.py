"""Turn the completed experiment scores into an offline results overview."""
from html import escape
from pathlib import Path

import pandas as pd

MODEL_NAMES = {'linear': 'Linear Regression', 'ridge': 'Ridge',
               'random_forest': 'Random Forest', 'training_median': 'Training median'}
LOCATION_NAMES = {
    'no_location': 'No location', 'coordinates': 'Coordinates',
    'listing': 'Listing neighbourhood', 'coords_listing': 'Coordinates + listing',
    'coords_listing_official': 'Coordinates + listing + official label',
    'coords_listing_census': 'Coordinates + listing + Census',
}
TARGET_NAMES = {'raw': 'Raw price', 'log': 'Log price'}

STYLE = """
body { margin: 0; background: #faf8f1; color: #26342e; font: 16px/1.55 system-ui, sans-serif; }
main { max-width: 1060px; padding: 38px 24px 56px; margin: auto; }
h1, h2, h3 { color: #244d42; line-height: 1.2; }
h1 { font-size: clamp(32px, 6vw, 54px); margin: 0 0 10px; }
h2 { font-size: 24px; margin: 0 0 12px; }
section, details { margin-top: 22px; padding: 20px; background: white; border: 1px solid #d9dfd6; border-radius: 8px; }
header p, .context { margin: 0; color: #4d6158; }
.verification { margin: 16px 0 0; padding: 12px; background: #e8eee7; border-radius: 4px; }
.verification.different { background: #f8ebd9; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 20px; }
.card { background: #e8eee7; padding: 16px; border-top: 3px solid #244d42; border-radius: 4px; }
.card strong { display: block; font-size: 27px; color: #244d42; }
.card p { margin: 5px 0 0; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; margin: 12px 0 4px; }
th, td { border-bottom: 1px solid #d9dfd6; padding: 8px 10px; text-align: left; }
th { background: #e8eee7; }
.location-chart { padding: 0; list-style: none; margin: 12px 0; }
.location-chart li { display: grid; grid-template-columns: minmax(176px, 1fr) 2fr 95px; gap: 10px; align-items: center; padding: 4px 0; }
.track { background: #edf0eb; border-radius: 4px; height: 13px; }
.mark { display: block; background: #244d42; border-radius: 4px; height: 13px; }
.focus .mark { background: #a85030; }
.value { text-align: right; font-variant-numeric: tabular-nums; }
summary { cursor: pointer; color: #244d42; font-weight: 650; }
a { color: #244d42; text-underline-offset: 3px; }
figure { margin: 16px 0 0; } img { max-width: 100%; }
@media (max-width: 600px) { main { padding: 22px 12px; } section { padding: 14px; }
.location-chart li { grid-template-columns: minmax(0, 1fr) 90px; gap: 6px; }
.location-chart .track { grid-column: 1 / -1; grid-row: auto; order: 1; } }
"""


def format_cad(value):
    return f'CAD {value:,.0f}'


def display_table(headers, rows):
    head = ''.join(f'<th scope="col">{escape(str(value))}</th>' for value in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in row) + '</tr>'
                   for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def run_label(row):
    return f'{MODEL_NAMES[row.model]} · {TARGET_NAMES[row.target]} · {LOCATION_NAMES[row.location]}'


def write_results_report(metrics, baseline, out, archive_status):
    """Write the overview from this run's in-memory scores, including subset runs."""
    mae = metrics.loc[metrics.MAE_CAD.idxmin()]
    rmse = metrics.loc[metrics.RMSE_CAD.idxmin()]
    cards = [('Lowest MAE in this run', format_cad(mae.MAE_CAD), run_label(mae)),
             ('Lowest RMSE in this run', format_cad(rmse.RMSE_CAD), run_label(rmse)),
             ('Training-median baseline MAE', format_cad(baseline['MAE_CAD']),
              'Median sale price from each training split')]
    cards_html = ''.join(
        f'<div class="card">{escape(label)}<strong>{escape(value)}</strong><p>{escape(note)}</p></div>'
        for label, value, note in cards)

    shared = metrics[(metrics.target == 'raw') & (metrics.location == 'coords_listing')]
    comparison = ''
    if len(shared) == 3:
        rows = [[MODEL_NAMES[r.model], format_cad(r.MAE_CAD), format_cad(r.RMSE_CAD), f'{r.R2:.3f}']
                for r in shared.itertuples()]
        rows.insert(0, ['Training median', format_cad(baseline['MAE_CAD']),
                        format_cad(baseline['RMSE_CAD']), f"{baseline['R2']:.3f}"])
        comparison = ('<section><h2>Model comparison</h2>'
                      '<p class="context">Raw-price models with coordinates + listing neighbourhood.</p>'
                      + display_table(['Model', 'MAE', 'RMSE', 'R²'], rows) + '</section>')

    rf = metrics[(metrics.model == 'random_forest') & (metrics.target == 'log')].set_index('location')
    location_view = ''
    if {'no_location', 'coordinates'}.issubset(rf.index):
        baseline_mae = rf.at['no_location', 'MAE_CAD']
        coord_mae = rf.at['coordinates', 'MAE_CAD']
        improvement = 100 * (1 - coord_mae / baseline_mae)
        direction = 'lowered' if improvement >= 0 else 'raised'
        bars = []
        for key in LOCATION_NAMES:
            if key in rf.index:
                value = rf.at[key, 'MAE_CAD']
                width = 100 * value / rf.MAE_CAD.max()
                cls = ' class="focus"' if key == 'coordinates' else ''
                bars.append(f'<li{cls}><span>{escape(LOCATION_NAMES[key])}</span>'
                            f'<span class="track" aria-hidden="true"><span class="mark" style="width:{width:.3f}%"></span></span>'
                            f'<strong class="value">{value:,.0f}</strong></li>')
        location_view = (
            '<section><h2>How location changed Random Forest</h2>'
            '<p class="context">Log-price model · MAE in CAD · Bars start at zero</p>'
            f'<ul class="location-chart">{"".join(bars)}</ul>'
            f'<p>Coordinates alone {direction} MAE by <strong>{abs(improvement):.1f}%</strong> '
            f'from {format_cad(baseline_mae)} to {format_cad(coord_mae)}.</p></section>')

    census_pairs = []
    for model, target in [('ridge', 'raw'), ('random_forest', 'log')]:
        pair = metrics[(metrics.model == model) & (metrics.target == target)].set_index('location')
        if {'coords_listing', 'coords_listing_census'}.issubset(pair.index):
            before, after = pair.loc['coords_listing'], pair.loc['coords_listing_census']
            census_pairs.append([MODEL_NAMES[model], TARGET_NAMES[target],
                f'{after.MAE_CAD - before.MAE_CAD:+,.0f}', f'{after.RMSE_CAD - before.RMSE_CAD:+,.0f}'])
    census_view = ''
    if census_pairs:
        census_view = ('<section><h2>What changed after adding Census?</h2>'
                       '<p class="context">Same model and target, with coordinates + listing as the baseline. '
                       'Changes are in CAD. Negative values mean lower error.</p>'
                       + display_table(['Model', 'Target', 'Change in MAE', 'Change in RMSE'], census_pairs)
                       + '</section>')

    all_rows = [[MODEL_NAMES[r.model], TARGET_NAMES[r.target], LOCATION_NAMES[r.location],
                 format_cad(r.MAE_CAD), format_cad(r.RMSE_CAD), f'{r.R2:.3f}']
                for r in metrics.itertuples()]
    all_scores = display_table(['Model', 'Target', 'Location', 'MAE', 'RMSE', 'R²'], all_rows)
    artifacts = [name for name in ('metrics.csv', 'fold_metrics.csv', 'oof_predictions.csv',
                                   'group_errors.csv', 'census_paired_errors.csv') if (out/name).is_file()]
    links = ' · '.join(f'<a href="{name}">{name}</a>' for name in artifacts)
    graphs = ''.join(
        f'<figure><img src="model_location_{target}.png" '
        f'alt="{TARGET_NAMES[target]} MAE and RMSE by model and location"></figure>'
        for target in TARGET_NAMES if (out/f'model_location_{target}.png').is_file())

    if archive_status == 'DIFFERENT':
        verification = ('<p class="verification different"><strong>Internal checks passed. '
                        'This rerun differs from the archived report.</strong> '
                        'See <a href="verification.json">verification.json</a> for exact differences. '
                        'The report uses the results in <code>model/saved_results/</code>.</p>')
    else:
        verification = ('<p class="verification"><strong>Internal checks passed. '
                        'The tested comparisons match the archived results.</strong></p>')
    path = Path(out)/'OPEN_RESULTS.html'
    path.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Housing experiment results</title><style>{STYLE}</style>
<main>
<header><h1>Housing experiment results</h1>
<p>{len(metrics)} completed comparisons · {int(mae.n):,} homes · Five grouped validation folds</p></header>
{verification}
<div class="cards">{cards_html}</div>
{comparison}{location_view}{census_view}
<details><summary>View all {len(metrics)} experiment scores</summary>{all_scores}</details>
<details><summary>View comparison charts</summary>{graphs}</details>
<section><h2>Result files</h2><p>{links}</p>
<p class="context">Errors are measured in CAD, including log-price models after back-transformation.
These exploratory scores use the historical grouped folds.</p></section>
</main></html>
""", encoding='utf-8')
    summary = [f'Lowest MAE:  {format_cad(mae.MAE_CAD)} | {run_label(mae)}',
               f'Lowest RMSE: {format_cad(rmse.RMSE_CAD)} | {run_label(rmse)}',
               f'Training-median baseline MAE: {format_cad(baseline["MAE_CAD"])}']
    if location_view:
        summary.append(f'Coordinates alone ({TARGET_NAMES["log"]} Random Forest): '
                       f'MAE {format_cad(baseline_mae)} -> {format_cad(coord_mae)}.')
    return path, summary
