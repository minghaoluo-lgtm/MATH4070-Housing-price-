"""A real Ridge example, using the same H1-H6 as the forest/location demos.
Run: python ridge_demo.py          (two interactive figures)
     python ridge_demo.py --no-show  (save figures and calculations only)
The alpha=100 model reproduces variant A of the original compare_location.py.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--no-show', action='store_true')
args = parser.parse_args()
if args.no_show:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
NUM = ['estimated_area_sqft', 'bedrooms', 'bathrooms', 'list_year', 'list_month']
CAT = ['home_type']
ALPHAS = [0, 1, 10, 100, 1000]


def preprocessing():
    # Exact preprocessing used in the original Ridge location study.
    return ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                                  StandardScaler()), NUM),
        ('category', make_pipeline(SimpleImputer(strategy='constant', fill_value='Unknown'),
                                   OneHotEncoder(handle_unknown='ignore', sparse_output=False)), CAT)
    ])


def short_name(name):
    name = name.replace('numeric__', '').replace('category__', '')
    return {'estimated_area_sqft': 'Estimated area', 'bedrooms': 'Bedrooms',
            'bathrooms': 'Bathrooms', 'list_year': 'Listing year', 'list_month': 'Listing month',
            'missingindicator_estimated_area_sqft': 'Area missing flag',
            'missingindicator_bedrooms': 'Bedrooms missing flag',
            'missingindicator_bathrooms': 'Bathrooms missing flag',
            'home_type_CONDO': 'Type: condo', 'home_type_HOUSE': 'Type: house',
            'home_type_DUPLEX_TRIPLEX_FOURPLEX': 'Type: duplex/triplex/fourplex'}.get(name, name)


data = pd.read_csv(ROOT / 'data/training_data.csv')
examples = pd.read_csv(ROOT / 'data/examples.csv')
assert data.property_id.is_unique
fit = data.loc[data.fold.ne(1)].copy()
valid = data.loc[data.fold.eq(1)].copy()
houses = examples.merge(valid, on='property_id', validate='one_to_one')
assert len(houses) == 6 and not set(houses.property_id) & set(fit.property_id)
prep = preprocessing()
X = prep.fit_transform(fit[NUM + CAT])
V = prep.transform(valid[NUM + CAT])
H = prep.transform(houses[NUM + CAT])
y = fit.sold_price.to_numpy()
names = prep.get_feature_names_out()
labels = [short_name(n) for n in names]
models, calculations = {}, []

# Centering leaves the intercept unpenalized. Minimum-norm OLS is used because
# full one-hot category columns plus an intercept are linearly dependent.
xc = X - X.mean(axis=0)
yc = y - y.mean()
beta0 = np.linalg.lstsq(xc, yc, rcond=1e-12)[0]
b0 = float(y.mean() - X.mean(axis=0) @ beta0)
for alpha in ALPHAS:
    if alpha == 0:
        beta, intercept = beta0, b0
    else:
        model = Ridge(alpha=alpha).fit(X, y)
        beta, intercept = model.coef_, float(model.intercept_)
    models[alpha] = (beta, intercept)
    train_pred = intercept + X @ beta
    val_pred = intercept + V @ beta
    sse = float(np.sum((y - train_pred) ** 2))
    norm2 = float(beta @ beta)
    calculations.append(dict(alpha=alpha, train_SSE_CAD2=sse,
        coefficient_norm2_CAD2=norm2, objective_at_alpha100_CAD2=sse + 100 * norm2,
        train_RMSE_CAD=float(np.sqrt(mean_squared_error(y, train_pred))),
        validation_MAE_CAD=float(mean_absolute_error(valid.sold_price, val_pred)),
        validation_RMSE_CAD=float(np.sqrt(mean_squared_error(valid.sold_price, val_pred)))))
metrics = pd.DataFrame(calculations)
metrics.to_csv(OUT / 'ridge_alpha_comparison.csv', index=False)
beta, intercept = models[100]
contrib = H * beta
pred = intercept + contrib.sum(axis=1)
# Independent centered normal-equation calculation checks the fitted alpha=100 model.
closed_beta = np.linalg.solve(xc.T @ xc + 100 * np.eye(X.shape[1]), xc.T @ yc)
assert np.allclose(beta, closed_beta, rtol=1e-8, atol=1e-5)
assert np.allclose(pred, Ridge(alpha=100).fit(X, y).predict(H), rtol=1e-10)
assert metrics.loc[metrics.alpha.eq(100), 'objective_at_alpha100_CAD2'].iloc[0] <= metrics.objective_at_alpha100_CAD2.min() * (1 + 1e-10)
assert np.all(np.diff(metrics.coefficient_norm2_CAD2) <= 1e-3)
assert np.all(np.diff(metrics.train_SSE_CAD2) >= -1)
houses['ridge_prediction_CAD'] = pred
houses['signed_error_prediction_minus_actual_CAD'] = pred - houses.sold_price
houses.to_csv(OUT / 'ridge_six_houses.csv', index=False)
pd.DataFrame([dict(example=houses.iloc[i].example, property_id=int(houses.iloc[i].property_id),
    feature=names[j], model_input=float(H[i,j]), coefficient_CAD=float(beta[j]),
    contribution_CAD=float(contrib[i,j]), intercept_CAD=intercept)
    for i in range(6) for j in range(len(names))]).to_csv(OUT / 'ridge_feature_contributions.csv', index=False)
scaler = prep.named_transformers_['numeric'].named_steps['standardscaler']
imputer = prep.named_transformers_['numeric'].named_steps['simpleimputer']
numeric_names = imputer.get_feature_names_out(NUM)
pd.DataFrame({'feature': numeric_names, 'training_mean': scaler.mean_,
              'training_scale': scaler.scale_}).to_csv(OUT / 'ridge_standardization.csv', index=False)

plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans'})
fig = plt.figure(figsize=(14, 8.5), facecolor='white')
fig.canvas.manager.set_window_title('Ridge: a real house calculation')
fig.suptitle('How Ridge predicts a house price', fontsize=18, y=.975)
fig.text(.5,.925, r'Prediction = intercept + sum of (model input $\times$ fitted coefficient)', ha='center', fontsize=13)
ax_radio = fig.add_axes([.025, .53, .07, .27])
radio = RadioButtons(ax_radio, houses.example.tolist(), active=0)
fig.text(.025,.83,'Choose a house', fontsize=10)
ax_info = fig.add_axes([.12,.65,.33,.22]); ax_info.axis('off')
ax_calc = fig.add_axes([.48,.22,.50,.65]); ax_calc.axis('off')
ax_price = fig.add_axes([.13,.25,.28,.29])
ax_sum = fig.add_axes([.48,.10,.50,.11]); ax_sum.axis('off')
fig.text(.025,.035, 'Same six real houses as the other demos. Alpha = 100; no location inputs.\n'
         '4,019 training houses; examples held out in fold 1. Contributions describe this fitted model, not causal effects.', fontsize=10)


def update_house(label):
    i = houses.example.tolist().index(label)
    r = houses.iloc[i]
    ax_info.clear(); ax_info.axis('off')
    ax_info.text(0,1, f'{label} / property {int(r.property_id)}', fontsize=14, va='top')
    ax_info.text(0,.78, f'Estimated area: {r.estimated_area_sqft:,.0f} sq ft\n'
        f'Bedrooms: {r.bedrooms:g}     Bathrooms: {r.bathrooms:g}\n'
        f'Type: {r.home_type}\nListing year / month: {int(r.list_year)} / {int(r.list_month)}',
        va='top', linespacing=1.6)
    z = H[i,0]
    ax_info.text(0,.04, 'Area becomes a standardized model input:\n'
        f'({r.estimated_area_sqft:,.0f} - {scaler.mean_[0]:,.1f}) / {scaler.scale_[0]:,.1f} = {z:.3f}',
        va='top', fontsize=10)
    ax_calc.clear(); ax_calc.axis('off')
    ax_calc.set_title('Every term used in this prediction', fontsize=13, pad=8)
    rows = [[labels[j], f'{H[i,j]:.3f}', f'{beta[j]/1000:,.2f}', f'{contrib[i,j]/1000:+,.2f}'] for j in range(len(names))]
    table = ax_calc.table(cellText=rows, colLabels=['Feature', 'Input', 'Coefficient\n(kCAD)', 'Contribution\n(kCAD)'],
        colWidths=[.46,.13,.19,.22], cellLoc='right', loc='center')
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1,2.1)
    for (row,col),cell in table.get_celld().items():
        cell.set_linewidth(.5); cell.set_edgecolor('0.65')
        cell.set_facecolor('0.93' if row == 0 else 'white')
        if col == 0: cell.set_text_props(ha='left')
    ax_sum.clear(); ax_sum.axis('off')
    ax_sum.text(0,.95, f'Intercept {intercept/1000:,.2f} + contributions {contrib[i].sum()/1000:+,.2f}\n'
        f'= predicted price {pred[i]/1000:,.2f} thousand CAD', va='top', fontsize=13)
    ax_sum.text(0,.20,'Displayed values are rounded; calculations use full precision.', fontsize=9)
    ax_price.clear()
    bars = ax_price.bar(['Actual sale','Ridge prediction'],[r.sold_price/1000,pred[i]/1000],color=['0.65','tab:blue'],width=.55)
    ax_price.bar_label(bars,fmt='%.1f',padding=4,fontsize=10)
    ax_price.set_ylabel('Price (thousand CAD)')
    ax_price.set_ylim(min(0,pred[i]/1000*1.2),max(r.sold_price,pred[i])/1000*1.25)
    ax_price.set_title(f'Prediction - actual = CAD {pred[i]-r.sold_price:+,.0f}',fontsize=11)
    ax_price.spines[['top','right']].set_visible(False)
    fig.canvas.draw_idle()


radio.on_clicked(update_house)
for i,label in enumerate(houses.example):
    radio.set_active(i)
    fig.savefig(OUT / f'ridge_{label}.png', dpi=150)
radio.set_active(0)

# Second window: the penalty changes fitting, not the final prediction formula.
fig2 = plt.figure(figsize=(13,8),facecolor='white')
fig2.canvas.manager.set_window_title('Ridge: why add a penalty?')
fig2.suptitle('What does the Ridge penalty do?',fontsize=18,y=.97)
fig2.text(.5,.90,r'Minimize: $\sum_i(y_i-b-z_i^T\beta)^2 + \alpha\sum_j\beta_j^2$',ha='center',fontsize=18)
fig2.text(.5,.85,'First term: training errors. Second term: coefficient size. The intercept b is not penalized.',ha='center',fontsize=11)
ax_alpha = fig2.add_axes([.025,.45,.09,.30])
alpha_labels = ['OLS (0)','1','10','100','1000']
alpha_radio = RadioButtons(ax_alpha,alpha_labels,active=3)
fig2.text(.025,.78,'Choose alpha',fontsize=10)
ax_coef = fig2.add_axes([.34,.29,.29,.47])
ax_loss = fig2.add_axes([.72,.30,.25,.43]); ax_loss.axis('off')
ax_note = fig2.add_axes([.15,.06,.81,.16]); ax_note.axis('off')


def update_alpha(label):
    a = ALPHAS[alpha_labels.index(label)]
    b,base = models[a]
    row = metrics.loc[metrics.alpha.eq(a)].iloc[0]
    ref = metrics.loc[metrics.alpha.eq(0)].iloc[0]
    ax_coef.clear()
    yy = np.arange(len(names))
    ax_coef.barh(yy-.18,beta0/1000,height=.36,color='0.72',label='OLS (alpha=0)')
    ax_coef.barh(yy+.18,b/1000,height=.36,color='tab:blue',label=f'Selected alpha={a}')
    ax_coef.set_yticks(yy,labels,fontsize=9)
    ax_coef.invert_yaxis(); ax_coef.axvline(0,color='0.5',lw=.7)
    ax_coef.set_xlabel('Coefficient (thousand CAD)')
    ax_coef.set_title('Same inputs, different fitted coefficients',fontsize=11)
    for legend in fig2.legends:
        legend.remove()
    handles, legend_labels = ax_coef.get_legend_handles_labels()
    fig2.legend(handles, legend_labels, fontsize=9, loc='center', bbox_to_anchor=(.84,.255))
    ax_loss.clear(); ax_loss.axis('off')
    norm_ratio = np.sqrt(row.coefficient_norm2_CAD2/ref.coefficient_norm2_CAD2)
    ax_loss.text(0,1,f'Alpha = {a}',va='top',fontsize=14)
    ax_loss.text(0,.85, f'Coefficient norm: {norm_ratio:.1%} of OLS\n\n'
        f'Training RMSE: CAD {row.train_RMSE_CAD:,.0f}\n'
        f'Fold 1 MAE: CAD {row.validation_MAE_CAD:,.0f}\n'
        f'Fold 1 RMSE: CAD {row.validation_RMSE_CAD:,.0f}\n\n'
        f'H1 prediction: CAD {base + H[0] @ b:,.0f}\n'
        f'H1 actual: CAD {houses.iloc[0].sold_price:,.0f}',va='top',linespacing=1.5,fontsize=11)
    ax_note.clear(); ax_note.axis('off')
    ax_note.text(0,1,'Larger alpha reduces the total coefficient norm; individual coefficients need not all shrink.\n'
        'It allows more training error to limit coefficient size. Better validation accuracy is not guaranteed.\n'
        'Alpha = 100 is the original study setting. These fold-1 comparisons explain the method; they do not select a new alpha.\n'
        'All fits use the same training-only preprocessing. Missing flags are standardized; type indicators stay 0 or 1.',
        va='top',fontsize=10,linespacing=1.7)
    fig2.canvas.draw_idle()


alpha_radio.on_clicked(update_alpha)
for j,a in enumerate(ALPHAS):
    alpha_radio.set_active(j)
    fig2.savefig(OUT / f'ridge_penalty_alpha{a}.png',dpi=150)
alpha_radio.set_active(3)
(OUT/'verification.json').write_text(json.dumps(dict(
    model='Original Ridge A. No location, raw price, alpha=100',train_rows=len(fit),
    validation_rows=len(valid),examples=houses.property_id.tolist(),feature_count=len(names),
    intercept_CAD=intercept,closed_form_max_coefficient_difference_CAD=float(np.max(np.abs(beta-closed_beta))),
    max_prediction_sum_difference_CAD=float(np.max(np.abs(pred-(intercept+H@beta)))),
    objective_at_alpha100_minimized_among_displayed_fits=True),indent=2))
print(houses[['example','property_id','sold_price','ridge_prediction_CAD']].to_string(index=False))
print('\nAlpha comparison (same training houses and held-out fold):')
print(metrics[['alpha','train_RMSE_CAD','validation_MAE_CAD','validation_RMSE_CAD']].to_string(index=False))
print('\nPASS: contribution sums and independent Ridge solution agree.')
print('Figure 1: click H1-H6. Figure 2: click alpha values. Saved images and CSVs are in outputs/.')
if not args.no_show:
    plt.show()
