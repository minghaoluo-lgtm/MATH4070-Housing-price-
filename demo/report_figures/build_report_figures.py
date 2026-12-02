"""Reproduce the data and plots used in the final report and presentation."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT/'model'
sys.path.insert(0, str(ROOT))

from model import linear_model, ridge_model
from model.location_features import VARIANTS
from model.preprocess import make_preprocessor
from model.run_experiments import load_data


PROPERTY = 5660
GREEN = '#244D42'
ORANGE = '#A85030'
BLUE = '#2379AE'
GRAY = '#B5B5B5'
LOCATIONS = ['no_location', 'coordinates', 'listing', 'coords_listing',
             'coords_listing_official', 'coords_listing_census']
LOCATION_LABELS = ['Property inputs only', 'Add coordinates', 'Add listing label',
                   'Add both', 'Both + official label', 'Both + Census statistics']
COEFFICIENT_LABELS = ['Estimated area', 'Bedrooms', 'Bathrooms', 'Listing year',
                      'Listing month', 'Area missing flag', 'Bedrooms missing flag',
                      'Bathrooms missing flag', 'Type: condo',
                      'Type: duplex/triplex/fourplex', 'Type: house']


def save_figure(fig, output, name):
    fig.savefig(output/f'{name}.pdf', bbox_inches='tight')
    fig.savefig(output/f'{name}.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def h1_figures(output):
    homes = load_data(MODEL/'data')
    training = homes.loc[homes.fold.ne(1)]
    h1 = homes.loc[homes.property_id.eq(PROPERTY)]
    if h1.fold.item() != 1:
        raise ValueError('The H1 example must be held out of the fit.')
    numeric, categorical = VARIANTS['no_location']
    features = numeric + categorical
    prep = make_preprocessor(numeric, categorical)
    design = prep.fit_transform(training[features])
    linear = linear_model.make_model().fit(design, training.sold_price)
    ridge = ridge_model.make_model().fit(design, training.sold_price)
    h1_design = prep.transform(h1[features])
    actual = h1.sold_price.item()
    area = h1.estimated_area_sqft.item()
    linear_price = linear.predict(h1_design).item()
    ridge_price = ridge.predict(h1_design).item()

    area_grid = np.linspace(800, 1800, 101)
    sweep = pd.concat([h1[features]] * len(area_grid), ignore_index=True)
    sweep['estimated_area_sqft'] = area_grid
    predictions = linear.predict(prep.transform(sweep))
    pd.DataFrame({'area_sq_ft': area_grid, 'prediction_CAD': predictions}).to_csv(
        output/'h1_linear_area_curve.csv', index=False)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(area_grid, predictions/1000, color=GREEN, linewidth=2.4)
    ax.vlines(area, actual/1000, linear_price/1000, color=GREEN, linestyles='dashed')
    ax.scatter(area, linear_price/1000, color=GREEN, zorder=3)
    ax.scatter(area, actual/1000, facecolors='white', edgecolors=ORANGE, zorder=3)
    ax.annotate(f'OLS prediction\n{linear_price/1000:,.1f}', (area, linear_price/1000),
                xytext=(0, 10), textcoords='offset points', ha='center', color=GREEN)
    ax.annotate(f'Actual sale\n{actual/1000:,.0f}', (area, actual/1000),
                xytext=(10, -15), textcoords='offset points', color=ORANGE)
    ax.set(xticks=[800, 1050, 1300, 1550, 1800], xlabel='Estimated area (sq ft)',
           ylabel='Sale price (CAD thousands)')
    ax.grid(axis='y', alpha=.25)
    save_figure(fig, output, 'demo_h1_linear')

    columns = prep.get_feature_names_out()
    coefficient_table = pd.DataFrame({'feature': columns, 'OLS_coefficient_CAD': linear.coef_,
                                      'Ridge_coefficient_CAD': ridge.coef_})
    coefficient_table.to_csv(output/'h1_coefficients.csv', index=False)
    y = np.arange(len(columns))
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.barh(y-.18, linear.coef_/1000, .36, color=GRAY, label='Linear regression')
    ax.barh(y+.18, ridge.coef_/1000, .36, color=BLUE, label='Ridge (α = 100)')
    ax.set(yticks=y, yticklabels=COEFFICIENT_LABELS, xlabel='Coefficient (thousand CAD)',
           title='Same inputs, different fitted coefficients')
    ax.invert_yaxis()
    ax.legend(frameon=False, loc='lower right')
    save_figure(fig, output, 'demo_ridge_coefficients')

    tree_data = pd.read_csv(HERE.parent/'forest_location/outputs/rf_all_tree_predictions.csv')
    tree_predictions = tree_data.loc[tree_data.property_id.eq(PROPERTY)].drop(columns='property_id').iloc[0]
    trees = np.arange(1, len(tree_predictions)+1)
    mean_price = tree_predictions.mean()
    pd.DataFrame({'tree': trees, 'prediction_CAD': tree_predictions.to_numpy()}).to_csv(
        output/'h1_tree_predictions.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(trees, tree_predictions/1000, color=BLUE, linewidth=.9)
    ax.axhline(mean_price/1000, color='#C23B32', linewidth=1.7, label='Forest mean')
    ax.axhline(actual/1000, color='black', linestyle='--', label='Actual sale')
    ax.set(xlabel='Tree number', ylabel='Price (CAD thousands)', title='H1: all 150 tree predictions')
    ax.grid(alpha=.15)
    ax.legend(frameon=False, loc='lower left')
    save_figure(fig, output, 'demo_h1_forest')
    pd.DataFrame([{'property_id': PROPERTY, 'actual_CAD': actual, 'estimated_area_sq_ft': area,
                   'OLS_CAD': linear_price, 'Ridge_CAD': ridge_price, 'forest_mean_CAD': mean_price,
                   'first_tree_CAD': tree_predictions.iloc[0],
                   'OLS_change_per_100_sq_ft_CAD': 100*(predictions[-1]-predictions[0])/1000}]).to_csv(
        output/'h1_prediction_summary.csv', index=False)
    print(f'H1 · OLS CAD {linear_price:,.0f} · Ridge CAD {ridge_price:,.0f} · RF CAD {mean_price:,.0f}')


def result_figures(results, output):
    metrics = pd.read_csv(results/'metrics.csv')
    models = metrics.loc[metrics.location.eq('coords_listing')]
    baseline = pd.read_csv(results/'median_baseline.csv')
    pd.concat([baseline, models], ignore_index=True).to_csv(output/'table2_models.csv', index=False)

    forest = metrics.loc[metrics.model.eq('random_forest')]
    loc = forest.loc[forest.target.eq('log')].set_index('location').loc[LOCATIONS]
    mae = loc.MAE_CAD.to_numpy()/1000
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    y = np.arange(len(mae))
    ax.barh(y, mae, color=[GREEN, ORANGE, GREEN, GREEN, GREEN, GREEN])
    for index, value in enumerate(mae):
        ax.text(value+3, index, f'{value:.1f}', va='center')
    ax.set(yticks=y, yticklabels=LOCATION_LABELS, xlabel='Pooled MAE (thousand CAD)', xlim=(0, 310))
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    save_figure(fig, output, 'forest_location')

    folds = pd.read_csv(results/'fold_metrics.csv')
    first = folds.loc[(folds.model.eq('random_forest')) & folds.target.eq('log')]
    first = first.pivot(index=['fold', 'n'], columns='location', values='MAE_CAD')
    running = first[['no_location','coordinates']].copy()
    running['change_CAD'] = running.coordinates-running.no_location
    running.reset_index().to_csv(output/'table3_rf_folds.csv', index=False)
    additions = ['coordinates', 'coords_listing', 'coords_listing_official', 'coords_listing_census']
    add = forest.loc[forest.location.isin(additions)]
    add.to_csv(output/'table4_rf_location_additions.csv', index=False)

    paired = pd.read_csv(results/'census_paired_errors.csv')
    ridge = paired.loc[paired.model.eq('ridge') & paired.target.eq('raw')].copy()
    ridge['before_CAD'] = (ridge.baseline_prediction_CAD-ridge.sold_price).abs()
    ridge['after_CAD'] = (ridge.census_prediction_CAD-ridge.sold_price).abs()
    example = ridge.set_index('property_id').loc[[3388, 8764]]
    example[['sold_price', 'before_CAD', 'after_CAD', 'delta_squared_error_CAD2']].to_csv(
        output/'table5_paired_ridge_examples.csv')
    change = ridge.delta_absolute_error_CAD
    counts = [int(change.lt(0).sum()), int(change.gt(0).sum())]
    worst = ridge.nlargest(50, 'before_CAD').delta_squared_error_CAD2.sum()
    net = ridge.delta_squared_error_CAD2.sum()
    share = 100*worst/net
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.6), layout='constrained')
    for ax, labels, values, xlabel, maximum, fmt in [
        (axes[0], ['Smaller error', 'Larger error'], counts, 'Sale records', 3200, ',d'),
        (axes[1], ['Worst 50 initially', 'Other 4,974'], [share, 100-share], 'Share of net drop (%)', 85, '.1f')]:
        bars = ax.barh(labels, values, color=[GREEN, ORANGE])
        ax.set(xlabel=xlabel, xlim=(0, maximum))
        suffix = '%' if fmt == '.1f' else ''
        ax.bar_label(bars, labels=[format(value, fmt)+suffix for value in values], padding=4)
        ax.invert_yaxis()
    save_figure(fig, output, 'ridge_paired_errors')
    print(f'Ridge + Census · {counts[0]:,} smaller errors · {counts[1]:,} larger errors · worst 50: {share:.1f}%')

    groups = pd.read_csv(results/'group_errors.csv')
    groups.loc[groups.model.eq('random_forest') & groups.location.eq('coords_listing')
               & groups.group_type.eq('price_band')].to_csv(output/'table6_rf_price_bands.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=MODEL/'saved_results',
                        help='Use the archived results or point to a completed full run.')
    parser.add_argument('--output', type=Path, default=HERE/'regenerated')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    h1_figures(args.output)
    result_figures(args.results, args.output)
    print(f'Figures and table data saved to {args.output.resolve()}')


if __name__ == '__main__':
    main()
