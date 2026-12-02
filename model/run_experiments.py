"""Reproduce model/location comparisons: python run_experiments.py --help."""
from pathlib import Path
from itertools import count
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .preprocess import make_preprocessor
from .location_features import VARIANTS, add_location_features
from .evaluation import scores, error_summaries, make_figures
from . import linear_model, ridge_model, random_forest_model

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
MODELS = {'linear': linear_model.make_model, 'ridge': ridge_model.make_model,
          'random_forest': random_forest_model.make_model}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(data_dir):
    homes = pd.read_csv(data_dir/'train.csv')
    folds = pd.read_csv(data_dir/'folds.csv')
    if len(homes) != 5024 or not homes.property_id.is_unique or not folds.property_id.is_unique:
        raise ValueError('Expected the archived 5,024 unique houses and a unique fold mapping')
    if set(homes.property_id) != set(folds.property_id):
        raise ValueError('House and fold IDs differ')
    homes = homes.merge(folds, on='property_id', validate='one_to_one', sort=False)
    if set(homes.fold) != {1, 2, 3, 4, 5} or homes.location_group.isna().any():
        raise ValueError('Missing/invalid folds or coordinate groups')
    if not homes.groupby('location_group').fold.nunique().eq(1).all():
        raise ValueError('A coordinate group crosses folds')
    if not np.isfinite(homes.sold_price).all() or not homes.sold_price.gt(0).all():
        raise ValueError('All target prices must be finite and positive')
    return homes


def new_output_folder(requested):
    if requested is not None:
        out = requested.resolve()
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise SystemExit(f'Output folder is not empty: {out}\nChoose an empty folder with --output.')
        return out

    for number in count(1):
        name = 'results' if number == 1 else f'results_{number}'
        out = PROJECT_ROOT/name
        try:
            out.mkdir()
        except FileExistsError:
            continue
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    parser.add_argument('--locations', nargs='+', choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument('--targets', nargs='+', choices=['raw','log'], default=['raw','log'])
    parser.add_argument('--output', type=Path,
                        help='Use an empty folder for this run (default: results, then results_2, etc.)')
    args = parser.parse_args()
    # Prevent repeated options from generating duplicate result rows.
    args.models, args.locations, args.targets = [list(dict.fromkeys(v)) for v in (args.models,args.locations,args.targets)]
    out = new_output_folder(args.output)
    print(f'Results folder: {out}', flush=True)
    start = time.perf_counter()
    data_dir = ROOT/'data'
    homes = load_data(data_dir)
    used_data = ['train.csv','folds.csv']
    if any(v in args.locations for v in ['coords_listing_official','coords_listing_census']):
        homes, matches = add_location_features(homes, data_dir)
        matches.to_csv(out/'geographic_matches.csv', index=False)
        used_data += ['boundary.geojson','profile.xlsx']
    y = homes.sold_price.to_numpy(float)
    predictions = homes[['property_id','location_group','fold','sold_price','home_type']].copy()
    rows, fold_rows = [], []
    median_prediction = np.full(len(homes), np.nan)
    for k in range(1,6):
        mask = homes.fold.eq(k).to_numpy()
        median_prediction[mask] = np.median(y[~mask])
    predictions['median_baseline'] = median_prediction
    baseline = dict(model='training_median', target='raw', n=len(y), **scores(y, median_prediction))
    pd.DataFrame([baseline]).to_csv(out/'median_baseline.csv', index=False)
    for model_name in args.models:
        for target in args.targets:
            for location in args.locations:
                t = time.perf_counter()
                numeric, categorical = VARIANTS[location]
                columns = numeric + categorical
                pred = np.full(len(homes), np.nan)
                for k in range(1,6):
                    valid = homes.fold.eq(k).to_numpy()
                    fit = ~valid
                    if set(homes.loc[fit,'location_group']) & set(homes.loc[valid,'location_group']):
                        raise ValueError('Training/validation group overlap')
                    pipeline = Pipeline([('prep',make_preprocessor(numeric,categorical)),
                                         ('model',MODELS[model_name]())])
                    yfit = np.log(y[fit]) if target == 'log' else y[fit]
                    # Limit BLAS oversubscription. The forest retains n_jobs=2.
                    with threadpool_limits(limits=1):
                        pipeline.fit(homes.loc[fit,columns],yfit)
                        p = pipeline.predict(homes.loc[valid,columns])
                    if target == 'log':
                        with np.errstate(over='raise', invalid='raise'):
                            p = np.exp(p)  # no smearing correction or prediction clipping
                    if not np.isfinite(p).all():
                        raise ValueError(f'Non-finite prediction: {model_name}/{target}/{location}')
                    pred[valid] = p
                    fold_rows.append(dict(model=model_name,target=target,location=location,fold=k,
                                          n=int(valid.sum()),**scores(y[valid],p)))
                rows.append(dict(model=model_name,target=target,location=location,n=len(y),**scores(y,pred)))
                predictions[f'{model_name}__{target}__{location}'] = pred
                # Checkpoint completed experiments; only final metadata marks completion.
                pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
                pd.DataFrame(fold_rows).to_csv(out/'fold_metrics.csv',index=False)
                predictions.to_csv(out/'oof_predictions.csv',index=False)
                print(f'{model_name:13s} {target:3s} {location:25s} MAE {rows[-1]["MAE_CAD"]:,.0f} '
                      f'RMSE {rows[-1]["RMSE_CAD"]:,.0f} ({time.perf_counter()-t:.1f}s)',flush=True)
    error_summaries(homes,predictions,rows,out)
    metrics = pd.DataFrame(rows)
    make_figures(metrics, out)
    metadata = {'status':'complete','completed_at_utc':datetime.now(timezone.utc).isoformat(),
        'python':platform.python_version(),'platform':platform.platform(),
        'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','matplotlib','openpyxl','threadpoolctl']},
        'data_sha256':{name:sha256(data_dir/name) for name in used_data},
        'code_sha256':{p.relative_to(PROJECT_ROOT).as_posix():sha256(p)
                       for p in [PROJECT_ROOT/'run_experiments.py', *sorted(ROOT.glob('*.py'))]},
        'models':args.models,'targets':args.targets,'locations':args.locations,
        'features':{k:dict(numeric=VARIANTS[k][0],categorical=VARIANTS[k][1]) for k in args.locations},
        'rows':len(homes),'fold_counts':homes.fold.value_counts().sort_index().to_dict(),
        'ridge_alpha':ridge_model.ALPHA,'forest_parameters':random_forest_model.PARAMETERS,
        'log_inverse':'exp, no smearing correction','prediction_clipping':False,
        'evaluation':'Historical grouped five-fold OOF; reused exploratory folds, not fresh independent test',
        'estimated_area_provenance_verified':False,'elapsed_seconds':time.perf_counter()-start}
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f'\nComplete: {len(rows)} comparisons')
    return out
