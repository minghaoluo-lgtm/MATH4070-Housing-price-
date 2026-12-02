"""Actual location partitioning only; same six houses as random_forest_demo.py.
Run: python location_demo.py
Point-in-polygon calculation retained from original compare_location.py.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
parser=argparse.ArgumentParser();parser.add_argument('--no-show',action='store_true');args=parser.parse_args()
if args.no_show:matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as Ring
from matplotlib.patches import Polygon
from matplotlib.widgets import RadioButtons
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs';OUT.mkdir(exist_ok=True)
homes=pd.read_csv(ROOT/'data/house_coordinates.csv')
examples=pd.read_csv(ROOT/'data/examples.csv');assert homes[['example','property_id']].equals(examples)
xy=homes[['longitude','latitude']].to_numpy()
features=json.loads((ROOT/'data/boundary.geojson').read_text(encoding='utf8'))['features']
# Original point-in-polygon code: no rectangles or invented boundaries.
matches=np.zeros(len(homes),dtype=int);edge=np.zeros(len(homes),dtype=bool);codes=np.zeros(len(homes),dtype=int)
for feature in features:
 geom=feature['geometry'];polygons=geom['coordinates'] if geom['type']=='MultiPolygon' else [geom['coordinates']]
 inside=np.zeros(len(homes),dtype=bool)
 for polygon in polygons:
  part=np.ones(len(homes),dtype=bool)
  for i,ring in enumerate(polygon):
   path=Ring(np.asarray(ring));a=path.contains_points(xy,radius=1e-9);b=path.contains_points(xy,radius=-1e-9)
   edge|=a!=b;part&=(a&b) if i==0 else ~(a|b)
  inside|=part
 matches+=inside;codes[inside]=int(feature['properties']['AREA_SHORT_CODE'])
homes['status']=np.select([~np.isfinite(xy).all(axis=1),edge|(matches>1),matches==0],['missing coordinates','ambiguous boundary','outside polygons'],default='matched')
homes['official_id']=pd.array(np.where(homes.status=='matched',codes,np.nan),dtype='Int64')
name_map={int(f['properties']['AREA_SHORT_CODE']):f['properties']['AREA_NAME'] for f in features}
homes['official_name']=homes.official_id.map(name_map)
assert homes.status.eq('matched').all()
homes.to_csv(OUT/'location_six_houses.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.parse_math':False})
colors=['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown']
fig=plt.figure(figsize=(15,9),facecolor='white');fig.canvas.manager.set_window_title('Demo 1 | Location partitioning')
fig.suptitle('Location of six houses',fontsize=16,y=.965)
# Use a simple plot title; detailed method notes are in README_CN_EN.md.
ax=fig.add_axes([.05,.17,.52,.69]);patches={}
for f in features:
 code=int(f['properties']['AREA_SHORT_CODE']);geom=f['geometry'];polys=geom['coordinates'] if geom['type']=='MultiPolygon' else [geom['coordinates']]
 patches[code]=[]
 for poly in polys:
  p=Polygon(poly[0],closed=True,facecolor='white',edgecolor='0.6',linewidth=.65);ax.add_patch(p);patches[code].append(p)
  for hole in poly[1:]:ax.add_patch(Polygon(hole,closed=True,facecolor='white',edgecolor='0.6',linewidth=.5))
for i,r in homes.iterrows():
 for p in patches[int(r.official_id)]:p.set_facecolor(colors[i]);p.set_alpha(.30)
 ax.scatter(r.longitude,r.latitude,s=65,color=colors[i],edgecolor='white',zorder=5)
 ax.annotate(r.example,(r.longitude,r.latitude),xytext=(-37,12) if i%2==0 else (12,-8),textcoords='offset points',fontsize=11,weight='normal',arrowprops=dict(arrowstyle='-',color=colors[i]),bbox=dict(facecolor='white',edgecolor='none',alpha=.85),zorder=6)
ax.set_xlim(homes.longitude.min()-.035,homes.longitude.max()+.035);ax.set_ylim(homes.latitude.min()-.016,homes.latitude.max()+.016)
ax.set_aspect(1/np.cos(np.deg2rad(homes.latitude.mean())));ax.set_xlabel('Longitude');ax.set_ylabel('Latitude');ax.set_title('Toronto neighbourhoods',fontsize=11)
ax_radio=fig.add_axes([.62,.57,.09,.27],facecolor='white');radio=RadioButtons(ax_radio,homes.example.tolist());fig.text(.62,.86,'Click a house:',weight='normal')
info=fig.add_axes([.73,.54,.25,.32]);info.axis('off')
ax_table=fig.add_axes([.61,.12,.37,.38]);ax_table.axis('off')
rows=[[r.example,str(r.property_id),f'{int(r.official_id)} / '+r.official_name.replace('St Lawrence-East Bayfront-The Islands','St Lawrence-East Bayfront-\nThe Islands')] for r in homes.itertuples()]
t=ax_table.table(cellText=rows,colLabels=['House','ID','Official neighbourhood'],cellLoc='left',loc='center',colWidths=[.14,.17,.69]);t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,2.35)
for (r,c),cell in t.get_celld().items():
 cell.set_edgecolor('0.6');cell.set_linewidth(.5);cell.set_facecolor('0.94' if r==0 else 'white')
 if r==0:cell.set_text_props(color='black',weight='normal')
fig.text(.5,.045,'Each house is assigned to the neighbourhood containing its coordinates.',ha='center',fontsize=10)
selection=ax.scatter([],[],s=230,facecolors='none',edgecolors='#102F42',linewidths=2,zorder=7)
def update(label):
 i=homes.example.tolist().index(label);r=homes.iloc[i];info.clear();info.axis('off')
 import textwrap
 info.text(0,1,f'{r.example} / Property {r.property_id}',fontsize=12,weight='normal',va='top')
 info.text(0,.82,f'Latitude:   {r.latitude:.6f}\nLongitude: {r.longitude:.6f}\n\nPoint-in-polygon result:\nOfficial area {r.official_id}\n'+textwrap.fill(r.official_name,24)+'\n\nStatus: matched',va='top',fontsize=11,linespacing=1.5)
 selection.set_offsets([[r.longitude,r.latitude]])
 for j,h in homes.iterrows():
  for p in patches[int(h.official_id)]:p.set_alpha(.35 if j==i else .12)
  for col in range(3):t[j+1,col].set_facecolor('0.92' if j==i else 'white')
 fig.canvas.draw_idle()
radio.on_clicked(update);update('H1');fig.savefig(OUT/'location_demo.png',dpi=160)
print(homes.to_string(index=False));print('Click H1-H6 to highlight each house and its matched neighbourhood.')
if not args.no_show:plt.show()
