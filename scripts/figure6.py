from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator,FormatStrFormatter
from revision_io import OUT as root
with (root/'Figure6.csv').open() as f:data=list(csv.DictReader(f))
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],"font.size":7.5,"axes.linewidth":.7,"pdf.fonttype":42,"svg.fonttype":"none"})
colors=['#5B8DB8','#D69A45','#8C8C8C','#167D5A','#A85A93']
fig=plt.figure(figsize=(210/25.4,174/25.4))
fig.legend(handles=[Patch(facecolor=c,edgecolor='#333333',linewidth=.55,label=l) for c,l in zip(colors,['Published supervised','Published general LLM','Published reference','CrystalAgent','Other matched methods'])],loc='upper center',bbox_to_anchor=(.52,.996),frameon=False,ncol=5,handlelength=1.15,handleheight=.75,handletextpad=.35,columnspacing=1.55,fontsize=8.1)
def name(m):
 if 'shot' in m:return m.replace(' ','\n',1)
 if m=='CrystalAgent backend':return 'CrystalAgent\nbackend'
 if m=='Direct DeepSeek':return 'Direct\nDeepSeek'
 return m.replace(' (','\n(')
for j,p in enumerate(['band_gap','formation_energy']):
 rows=[r for r in data if r['property']==p]
 assert len(rows)==23 and rows[18]['evaluation']=='Reconstructed'
 xs=list(range(18))+[18.95,21.05,22.72,24.39,26.06]
 cap=[3.02,3.62][j];ylim=[3.45,4.18][j]
 top=17+82*j
 scale=195/168
 xs=[x*scale for x in xs]
 ax=fig.add_axes([13/210,1-(top+51)/174,195/210,51/174])
 ax.set_xlim(-.85*scale,26.95*scale);ax.set_ylim(0,ylim)
 ax.yaxis.set_major_locator(MultipleLocator(.5));ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
 ax.tick_params(axis='y',labelsize=7.8,length=3,pad=2)
 ax.set_ylabel(['Band-gap MAE (eV)','Formation-energy MAE (eV/atom)'][j],fontsize=8.7,labelpad=3.5)
 ax.spines[['top','right']].set_visible(False)
 ax.set_axisbelow(True)
 ax.grid(axis='y',color='#D8D8D8',linewidth=.48,linestyle=(0,(3,2)))
 fig.text(.012,1-(top-3)/174,['(a)','(b)'][j],fontsize=10.2,weight='bold',va='center')
 for pos in [17.77,20.13]:ax.axvline(pos*scale,ls=(0,(2,2)),color='#777777',lw=.65)
 for x,t in [(8.45,'Published benchmarks (context only)'),(18.95,'Full set*'),(23.55,'Matched CIFs (n = 1,000)')]:
  ax.text(x*scale,1.032,t,transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=7.65,weight='bold',color='#353535')
 ax.set_xticks(xs,[name(r['method']) for r in rows],rotation=55,ha='right',rotation_mode='anchor',fontsize=7.05)
 ax.tick_params(axis='x',length=0,pad=3.2)
 for i,(x,r) in enumerate(zip(xs,rows)):
  if not r['mae']:
   ax.text(x,.045,'Invalid',rotation=90,ha='center',va='bottom',color='#686868',weight='bold',fontsize=7.0)
   continue
  v=float(r['mae']);h=min(v,cap)
  color=colors[0 if i<7 else 1 if i<16 else 2 if i<18 else 3 if i<20 else 4]
  ax.bar(x,h,width=.68 if i<18 else .88,color=color,edgecolor='#333333',linewidth=.42,zorder=2)
  if v>cap:
   for off in [-.045,.045]:
    X=[x+off-.104,x+off+.104];Y=[h-.094*ylim,h-.058*ylim]
    for c,w in [('white',2.6),('#333333',.55)]:ax.plot(X,Y,color=c,linewidth=w,solid_capstyle='butt',zorder=3)
  if i<18:
   label=f'{v:.3f}'+('†' if v>cap else '')
   offset=2.3 if v<=cap else 3.6
  else:
   cov=int(r['valid'])/int(r['assigned'])
   label=f'{v:.4f}'
   if j==0:label+='\n'+format(float(r['clipped_mae']),'.4f')
   label+='\n('+format(cov,'.2%' if i==18 else '.1%')+')'
   offset=2.7
  ax.annotate(label,(x,h),xytext=(0,offset),textcoords='offset points',ha='center',va='bottom',fontsize=6.7 if i<18 else 6.05,linespacing=1.12,weight='bold' if v>cap else 'normal')
fig.savefig(root/'Figure6_wide.svg')
fig.savefig(root/'Figure6_wide.pdf')
