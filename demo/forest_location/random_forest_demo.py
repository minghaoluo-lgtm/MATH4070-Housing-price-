"""Ordinary Random Forest, original no-location/raw-price experiment.
Run: python random_forest_demo.py
Uses the SAME six real houses as location_demo.py. No location inputs.
"""
from pathlib import Path
import argparse, copy, json
import numpy as np
import pandas as pd
import matplotlib
parser=argparse.ArgumentParser()
parser.add_argument('--no-show',action='store_true',help='Save figures without opening a window')
args=parser.parse_args()
if args.no_show: matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import plot_tree

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs';OUT.mkdir(exist_ok=True)
NUM=['estimated_area_sqft','bedrooms','bathrooms','list_year','list_month']
CAT=['home_type']
FOREST=dict(n_estimators=150,max_depth=15,min_samples_leaf=2,random_state=42,n_jobs=2)
# Same preprocessing and parameters as original test_rf_location.py:
# VARIANTS['No location'], target='raw'. Only the demonstration UI is new.
prep=ColumnTransformer([
 ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),
                      ('standardize',StandardScaler())]),NUM),
 ('category',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='Unknown')),
                       ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)
],remainder='drop')
model=Pipeline([('prep',prep),('forest',RandomForestRegressor(**FOREST))])
data=pd.read_csv(ROOT/'data/training_data.csv')
examples=pd.read_csv(ROOT/'data/examples.csv')
assert not {'latitude','longitude','neighbourhood','official_id','household_income','apartment_share'} & set(data.columns)
fit=data.loc[data.fold.ne(1)].copy()
valid=data.loc[data.fold.eq(1)].copy()
houses=examples.merge(valid,on='property_id',validate='one_to_one')
assert len(houses)==6 and not set(houses.property_id)&set(fit.property_id)
print(f'Training the original 150-tree forest on {len(fit):,} real houses...',flush=True)
model.fit(fit[NUM+CAT],fit.sold_price)
forest=model.named_steps['forest'];tree=forest.estimators_[0]
X=model.named_steps['prep'].transform(houses[NUM+CAT])
outputs=np.column_stack([t.predict(X) for t in forest.estimators_])
houses['tree_1_leaf']=tree.apply(X)
houses['tree_1_prediction_CAD']=outputs[:,0]
houses['forest_prediction_CAD']=model.predict(houses[NUM+CAT])
assert np.allclose(outputs.mean(axis=1),houses.forest_prediction_CAD)
# Verify this is the archived no-location/raw-price model, not a new variant.
saved=pd.read_csv(ROOT/'data/archived_no_location_predictions.csv').set_index('property_id')
p=model.predict(valid[NUM+CAT]);reference=saved.loc[valid.property_id,'No location [raw]'].to_numpy()
assert np.allclose(p,reference,rtol=1e-9,atol=1e-4)
max_difference=float(np.abs(p-reference).max())
# Check every displayed leaf against its actual bootstrap training prices.
Xfit=model.named_steps['prep'].transform(fit[NUM+CAT]);leaf_fit=tree.apply(Xfit)
w=np.bincount(forest.estimators_samples_[0],minlength=len(fit));members=[]
for leaf in houses.tree_1_leaf.unique():
 mask=(leaf_fit==leaf)&(w>0)
 assert np.isclose(np.average(fit.sold_price[mask],weights=w[mask]),tree.tree_.value[leaf,0,0])
 q=fit.loc[mask,['property_id','sold_price']].copy();q['bootstrap_count']=w[mask];q['leaf_id']=leaf;members.append(q)
pd.concat(members).to_csv(OUT/'rf_leaf_training_members.csv',index=False)
houses.to_csv(OUT/'rf_six_houses.csv',index=False)
all_tree=pd.DataFrame(outputs,columns=[f'tree_{i+1}_CAD' for i in range(150)]);all_tree.insert(0,'property_id',houses.property_id)
all_tree.to_csv(OUT/'rf_all_tree_predictions.csv',index=False)
scaler=model.named_steps['prep'].named_transformers_['numeric'].named_steps['standardize']
names=list(model.named_steps['prep'].get_feature_names_out())
pretty={'estimated_area_sqft':'Est. area (sq ft)','bedrooms':'Bedrooms','bathrooms':'Bathrooms','list_year':'Listing year','list_month':'Listing month'}
feature_names=[pretty.get(n.replace('numeric__',''),n.replace('category__','').replace('numeric__','')) for n in names]

def path_for(i):
 node=0;path=[]
 while tree.tree_.children_left[node]!=tree.tree_.children_right[node]:
  j=int(tree.tree_.feature[node]);v=float(X[i,j]);t=float(tree.tree_.threshold[node]);left=v<=t
  if j<len(NUM): v=v*scaler.scale_[j]+scaler.mean_[j];t=t*scaler.scale_[j]+scaler.mean_[j]
  path.append(dict(step=len(path)+1,node=node,feature=feature_names[j],value=v,threshold=t,branch='LEFT' if left else 'RIGHT'))
  node=int(tree.tree_.children_left[node] if left else tree.tree_.children_right[node])
 assert node==houses.iloc[i].tree_1_leaf
 return path
pd.DataFrame([dict(example=houses.iloc[i].example,**p) for i in range(6) for p in path_for(i)]).to_csv(OUT/'rf_all_six_decision_paths.csv',index=False)
# A DISPLAY COPY converts thresholds back to original units and prices to kCAD.
# The fitted model used for all predictions is unchanged.
display_tree=copy.deepcopy(tree)
for n in range(display_tree.tree_.node_count):
 j=int(display_tree.tree_.feature[n])
 if 0<=j<len(NUM):display_tree.tree_.threshold[n]=tree.tree_.threshold[n]*scaler.scale_[j]+scaler.mean_[j]
display_tree.tree_.value[:]/=1000
plt.rcParams.update({'font.size':10,'text.parse_math':False,'font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(16,9.5),facecolor='white')
fig.canvas.manager.set_window_title('Demo 2 | Ordinary Random Forest')
fig.suptitle('Random forest example',fontsize=16,y=.975)
fig.text(.5,.935,'150 trees, using house features only',ha='center',fontsize=11)
ax_tree=fig.add_axes([.025,.46,.55,.42]);plot_tree(display_tree,max_depth=2,feature_names=feature_names,filled=False,rounded=False,impurity=False,precision=1,fontsize=8,ax=ax_tree)
ax_tree.set_title('First tree (top 3 levels)\nPrices in thousand CAD; [...] means more branches',fontsize=11)
ax_path=fig.add_axes([.60,.38,.38,.49]);ax_path.axis('off')
ax_radio=fig.add_axes([.035,.23,.06,.19],facecolor='white');radio=RadioButtons(ax_radio,houses.example.tolist(),active=0)
fig.text(.035,.435,'Click a house:',fontsize=11,weight='normal')
ax_prices=fig.add_axes([.15,.18,.40,.23])
ax_table=fig.add_axes([.60,.09,.38,.25]);ax_table.axis('off')
rows=[[r.example,str(r.property_id),str(r.tree_1_leaf),f'{r.forest_prediction_CAD/1000:,.1f}',f'{r.sold_price/1000:,.1f}'] for r in houses.itertuples()]
table=ax_table.table(cellText=rows,colLabels=['House','ID','Leaf*','Forest k$','Actual k$'],cellLoc='center',loc='center');table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.7)
for (r,c),cell in table.get_celld().items():
 cell.set_edgecolor('0.6');cell.set_linewidth(.5);cell.set_facecolor('0.94' if r==0 else 'white')
 if r==0:cell.set_text_props(color='black',weight='normal')
fig.text(.60,.065,'*Leaf number in the first tree. k$ = thousand CAD.',fontsize=9)
fig.text(.035,.075,'Trained on 4,019 houses. The six examples were held out.\nFinal prediction = average of the 150 tree predictions.',fontsize=10)
# Data limitations and source details are recorded in README_CN_EN.md.

def update(label):
 i=houses.example.tolist().index(label);r=houses.iloc[i];path=path_for(i)
 ax_path.clear();ax_path.axis('off')
 ax_path.text(0,1,f'{label}: decisions in the first tree',va='top',fontsize=12,weight='normal')
 lines=[f"{p['step']:2}. {p['feature']}: {p['value']:,.1f} {'<=' if p['branch']=='LEFT' else '>'} {p['threshold']:,.1f}  -> {p['branch']}" for p in path]
 ax_path.text(0,.92,'\n'.join(lines),va='top',fontsize=9.5,linespacing=1.45)
 ax_path.text(0,.04,f"Leaf {r.tree_1_leaf} -> Tree 1: ${r.tree_1_prediction_CAD:,.0f}\n150-tree average: ${r.forest_prediction_CAD:,.0f} | Actual: ${r.sold_price:,.0f}",va='bottom',fontsize=10,weight='normal',color='black')
 ax_prices.clear();ax_prices.plot(np.arange(1,151),outputs[i]/1000,color='tab:blue',linewidth=.9)
 ax_prices.axhline(r.forest_prediction_CAD/1000,color='tab:red',linewidth=2,label='Forest mean')
 ax_prices.axhline(r.sold_price/1000,color='black',linestyle='--',label='Actual sale')
 ax_prices.set(title=f'{label}: all 150 tree predictions',xlabel='Tree number',ylabel='Price (CAD thousands)');ax_prices.legend(fontsize=8,loc='best');ax_prices.grid(alpha=.15)
 for row in range(1,7):
  for col in range(5):table[row,col].set_facecolor('0.92' if row==i+1 else 'white')
 fig.canvas.draw_idle()
radio.on_clicked(update);update('H1')
fig.savefig(OUT/'random_forest_demo.png',dpi=160)
# Also save each house view for use without a live Python window.
for i,label in enumerate(houses.example):
 radio.set_active(i);fig.savefig(OUT/f'rf_{label}.png',dpi=130)
radio.set_active(0)
(OUT/'rf_verification.json').write_text(json.dumps({'model':'original No location [raw]','features':NUM+CAT,'parameters':FOREST,'fit_rows':len(fit),'fold':1,'validation_rows':len(valid),'example_ids':houses.property_id.tolist(),'max_difference_from_archived_predictions_CAD':max_difference,'bootstrap_leaf_means_verified':True},indent=2))
print(houses[['example','property_id','tree_1_leaf','forest_prediction_CAD','sold_price']].to_string(index=False))
print('PASS: predictions reproduce the original No location [raw] experiment.')
print('Click H1-H6 in the window to change the full decision path and tree predictions.')
if not args.no_show:plt.show()
