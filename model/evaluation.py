"""CAD metrics, held-out error summaries and simple report figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def scores(y, prediction):
    return {'MAE_CAD': float(mean_absolute_error(y, prediction)),
            'RMSE_CAD': float(np.sqrt(mean_squared_error(y, prediction))),
            'R2': float(r2_score(y, prediction)),
            'Mean_Signed_Error_CAD': float(np.mean(prediction - y)),
            'negative_predictions': int((prediction < 0).sum())}


def error_summaries(homes, predictions, experiment_rows, out):
    y = homes.sold_price.to_numpy(float)
    bands = pd.cut(y, [-np.inf, 1e6, 2e6, np.inf], right=False,
                   labels=['Below 1m', '1m to <2m', '2m+'])
    groups, comparisons, paired = [], [], []
    for row in experiment_rows:
        model, target, location = (row[k] for k in ['model', 'target', 'location'])
        pred = predictions[f'{model}__{target}__{location}'].to_numpy()
        for kind, labels in [('price_band', bands), ('home_type', homes.home_type.fillna('Unknown'))]:
            for label in pd.unique(labels):
                mask = np.asarray(labels == label)
                groups.append(dict(model=model, target=target, location=location,
                    group_type=kind, group=str(label), n=int(mask.sum()), **scores(y[mask], pred[mask])))
        base_location = 'coords_listing' if location in ('coords_listing_official', 'coords_listing_census') else 'no_location'
        key = f'{model}__{target}__{base_location}'
        if location == base_location or key not in predictions:
            continue
        old = predictions[key].to_numpy()
        delta_abs = np.abs(pred-y) - np.abs(old-y)
        delta_sq = (pred-y)**2 - (old-y)**2
        comparisons.append(dict(model=model, target=target, location=location, baseline=base_location,
            delta_MAE_CAD=float(delta_abs.mean()), delta_RMSE_CAD=scores(y,pred)['RMSE_CAD']-scores(y,old)['RMSE_CAD'],
            improved_homes=int((delta_abs < -1e-6).sum()), worsened_homes=int((delta_abs > 1e-6).sum()),
            unchanged_homes=int((np.abs(delta_abs) <= 1e-6).sum())))
        # Save paired errors for the central Census question, not only a proposed explanation.
        if location == 'coords_listing_census':
            p = homes[['property_id', 'fold', 'sold_price', 'home_type']].copy()
            p['model'], p['target'] = model, target
            p['baseline_prediction_CAD'], p['census_prediction_CAD'] = old, pred
            p['delta_absolute_error_CAD'], p['delta_squared_error_CAD2'] = delta_abs, delta_sq
            paired.append(p)
    pd.DataFrame(groups).to_csv(out/'group_errors.csv', index=False)
    pd.DataFrame(comparisons).to_csv(out/'location_deltas.csv', index=False)
    if paired:
        pd.concat(paired, ignore_index=True).to_csv(out/'census_paired_errors.csv', index=False)


def make_figures(metrics, out):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    names = {'no_location':'None', 'coordinates':'Coordinates', 'listing':'Listing',
             'coords_listing':'Coords +\nlisting', 'coords_listing_official':'Both +\nofficial label',
             'coords_listing_census':'Both +\nCensus'}
    for target in metrics.target.unique():
        d = metrics[metrics.target.eq(target)]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
        for ax, metric in zip(axes, ['MAE_CAD', 'RMSE_CAD']):
            table = d.pivot(index='location', columns='model', values=metric) / 1000
            order = [k for k in names if k in table.index]
            table = table.loc[order].rename(index=names, columns={'linear':'OLS','ridge':'Ridge','random_forest':'RF'})
            table.plot.bar(ax=ax, rot=0)
            ax.set_ylabel(metric.replace('_CAD','') + ' (thousand CAD)')
            ax.set_xlabel('Input features'); ax.set_title('Lower is better')
            ax.tick_params(axis='x', labelsize=8)
            ax.set_ylim(0,table.max().max()*1.25)
            ax.legend(title=None,ncol=len(table.columns),loc='upper right',fontsize=9)
        fig.suptitle(f'{target.capitalize()} target: same 5,024 homes and five grouped folds')
        fig.savefig(out/f'model_location_{target}.png', dpi=160)
        plt.close(fig)
