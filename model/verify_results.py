"""Verify the current run and measure agreement with the archived report."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .run_experiments import ROOT, PROJECT_ROOT, load_data, sha256
from .evaluation import scores
from .results_report import write_results_report


def check(condition, message):
    if not condition:
        raise ValueError(message)


def differences(actual, reference, metrics, source):
    for metric in metrics:
        current, archived = float(actual[metric]), float(reference[metric])
        if not np.isclose(current, archived, rtol=1e-10, atol=0.01):
            yield {'source': source, 'metric': metric, 'current': current,
                   'archived': archived, 'difference': current-archived}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=PROJECT_ROOT/'results')
    args = parser.parse_args()
    verify(args.results)


def verify(out):
    out = out.resolve()
    meta = json.loads((out/'run_metadata.json').read_text(encoding='utf-8'))
    check(meta['status'] == 'complete', 'Run is incomplete')
    for name, digest in meta['data_sha256'].items():
        check(sha256(ROOT/'data'/name) == digest, f'Input changed: {name}')
    for name, digest in meta['code_sha256'].items():
        check(sha256(PROJECT_ROOT/name) == digest, f'Code changed since run: {name}')
    homes = load_data(ROOT/'data')
    predictions = pd.read_csv(out/'oof_predictions.csv')
    metrics = pd.read_csv(out/'metrics.csv')
    folds = pd.read_csv(out/'fold_metrics.csv')
    check(predictions.property_id.tolist() == homes.property_id.tolist(), 'Prediction row order/IDs changed')
    check(np.array_equal(predictions.fold,homes.fold), 'Fold assignment changed')
    check(np.array_equal(predictions.sold_price,homes.sold_price), 'Prediction target values changed')
    keys = ['model','target','location']
    expected = {(m,t,l) for m in meta['models'] for t in meta['targets'] for l in meta['locations']}
    check(set(map(tuple,metrics[keys].to_numpy())) == expected and len(metrics) == len(expected), 'Missing/duplicate experiment')
    check(len(folds)==5*len(metrics) and not folds.duplicated(keys+['fold']).any(), 'Invalid fold metrics')
    y = homes.sold_price.to_numpy(float)
    for row in metrics.to_dict('records'):
        p = predictions[f"{row['model']}__{row['target']}__{row['location']}"].to_numpy()
        check(np.isfinite(p).all() and row['n']==len(y), 'Invalid OOF coverage')
        for metric, value in scores(y,p).items():
            check(np.isclose(row[metric],value,rtol=1e-10,atol=1e-5), f'Incorrect pooled metric: {metric}')
        selected = folds
        for key in keys:
            selected = selected[selected[key].eq(row[key])]
        check(set(selected.fold)=={1,2,3,4,5}, 'Expected all five folds')
        for record in selected.to_dict('records'):
            mask = homes.fold.eq(record['fold']).to_numpy()
            check(record['n']==int(mask.sum()), 'Incorrect fold size')
            for metric,value in scores(y[mask],p[mask]).items():
                check(np.isclose(record[metric],value,rtol=1e-10,atol=1e-5),'Incorrect fold score')
    for k in range(1,6):
        mask = homes.fold.eq(k)
        check(np.allclose(predictions.loc[mask,'median_baseline'],np.median(y[~mask])), 'Median baseline used validation prices')
    baseline = pd.read_csv(out/'median_baseline.csv').iloc[0].to_dict()
    for metric, value in scores(y, predictions.median_baseline.to_numpy()).items():
        check(np.isclose(baseline[metric], value, rtol=1e-10, atol=1e-5), f'Incorrect baseline metric: {metric}')

    # Compare the rerun with the report's frozen 36 rows and independent earlier studies.
    archived_metrics = ('MAE_CAD', 'RMSE_CAD', 'R2')
    archived_differences = []
    reference = pd.read_csv(ROOT/'reference_results/report_metrics.csv').set_index(keys)
    for row in metrics.to_dict('records'):
        key = tuple(row[col] for col in keys)
        archived_differences.extend(differences(row, reference.loc[key], archived_metrics,
                                                'report/'+'/'.join(key)))

    mapping = {'No location':'no_location','Coordinates only':'coordinates',
               'Listing neighbourhood only':'listing','Coordinates + listing neighbourhood':'coords_listing'}
    old = pd.read_csv(ROOT/'reference_results/rf_location_metrics.csv')
    old_pred = pd.read_csv(ROOT/'reference_results/rf_location_oof_predictions.csv').set_index('property_id')
    rf_checks, max_rf_difference = 0, 0.0
    for row in old.to_dict('records'):
        loc = mapping[row['variant']]
        key = f"random_forest__{row['target']}__{loc}"
        if key not in predictions:
            continue
        actual = metrics[(metrics.model=='random_forest') & (metrics.target==row['target']) & (metrics.location==loc)].iloc[0]
        archived_differences.extend(differences(actual,row,archived_metrics,f'earlier RF/{key}'))
        difference = np.max(np.abs(predictions[key].to_numpy()-old_pred.loc[homes.property_id,f"{row['variant']} [{row['target']}]"]))
        if difference >= 0.01:
            archived_differences.append({'source':f'earlier RF/{key}',
                                         'metric':'max_prediction_difference_CAD','difference':float(difference)})
        max_rf_difference = max(max_rf_difference,float(difference))
        rf_checks += 1
    ridge_mapping = {'A. No location':'no_location','B. Coordinates':'coordinates',
                     'C. Coordinates + listing neighbourhood':'coords_listing',
                     'E. Original + two census features':'coords_listing_census'}
    ridge_checks = 0
    for row in pd.read_csv(ROOT/'reference_results/ridge_location_metrics.csv').to_dict('records'):
        if row['model'] not in ridge_mapping:
            continue
        d = metrics[(metrics.model=='ridge') & (metrics.target=='raw') & (metrics.location==ridge_mapping[row['model']])]
        if d.empty:
            continue
        archived_differences.extend(differences(d.iloc[0],row,('MAE_CAD','RMSE_CAD'),f'earlier Ridge/{row["model"]}'))
        ridge_checks += 1
    geographic_checks = 0
    if (out/'geographic_matches.csv').exists():
        new = pd.read_csv(out/'geographic_matches.csv').set_index('property_id')
        old_geo = pd.read_csv(ROOT/'reference_results/geographic_matches.csv').set_index('property_id').loc[homes.property_id]
        check(new.index.tolist()==homes.property_id.tolist(), 'Geographic row mismatch')
        check(new.status.eq('matched').all(), 'Unmatched coordinates')
        for col in ['official_id','household_income','apartment_share']:
            check(np.allclose(new[col],old_geo[col],rtol=1e-12,atol=1e-10),'Archived geographic join mismatch')
        geographic_checks = len(new)
    archive_status = 'DIFFERENT' if archived_differences else 'MATCH'
    report = {'status':'ARCHIVE_DIFFERENT' if archived_differences else 'PASS',
              'internal_consistency':'PASS','archived_reproduction':archive_status,
              'experiments_checked':len(metrics),'fold_scores_checked':len(folds),
              'rf_archived_comparisons':rf_checks,'max_rf_prediction_difference_CAD':max_rf_difference,
              'ridge_archived_comparisons':ridge_checks,'geographic_rows_checked':geographic_checks,
              'archive_differences':archived_differences,
              'note':'Internal checks validate the rerun. Archived reproduction compares it with prior results.'}
    (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    page, summary = write_results_report(metrics, baseline, out, archive_status)
    print('\n'.join(summary))
    print(f'\nInternal checks: PASS ({len(metrics)} comparisons, {len(folds)} fold scores)')
    print(f'Archived report comparison: {archive_status}')
    if archived_differences:
        print('See verification.json for exact differences. The report uses model/saved_results/.')
    print(f'\nOpen the results overview in a browser:\n{page.as_uri()}',flush=True)
    return report


if __name__ == '__main__':
    main()
