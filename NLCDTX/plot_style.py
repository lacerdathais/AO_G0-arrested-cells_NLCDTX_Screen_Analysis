import numpy as np
import pandas as pd
import logging
for logger_name in ('fontTools', 'fontTools.subset', 'fontTools.ttLib'):
    logging.getLogger(logger_name).setLevel(logging.ERROR)
for logger_name in list(logging.Logger.manager.loggerDict):
    if logger_name.startswith('fontTools.'):
        logging.getLogger(logger_name).setLevel(logging.ERROR)
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

def apply_style():
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],'font.size':11,'axes.labelsize':11,'axes.titlesize':14,'axes.titleweight':'semibold','axes.titlelocation':'left','axes.titlepad':14,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'axes.edgecolor':'#555555','axes.labelcolor':'#252525','xtick.color':'#555555','ytick.color':'#555555','xtick.labelsize':10,'ytick.labelsize':10,'xtick.major.size':3,'ytick.major.size':3,'legend.frameon':False,'legend.fontsize':10,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':600,'figure.dpi':140})

def save(fig,out,name):
    if not getattr(fig,"get_layout_engine",lambda:None)() and not fig.texts and not any(a.get_label()=="<colorbar>" for a in fig.axes): fig.tight_layout()
    for ext in ('pdf','svg','png'):
        fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=600)
    plt.show(); plt.close(fig)

def scatter_style(ax):
    ax.set_axisbelow(True); ax.grid(axis='y',color='#E9EBEF',linewidth=.65)

def label_points(ax,frame,x,y,mask,label_col,short,color='#0C20D5'):
    valid = np.isfinite(pd.to_numeric(frame[x], errors="coerce")) & np.isfinite(pd.to_numeric(frame[y], errors="coerce"))
    mask = pd.Series(mask, index=frame.index).fillna(False).astype(bool)
    texts=[]
    for _,row in frame.loc[mask & valid].iterrows():
        texts.append(ax.text(row[x],row[y],short(row[label_col]),fontsize=12,fontweight='semibold',color=color,zorder=10,path_effects=[pe.withStroke(linewidth=3,foreground='white')]))
    if texts:
        from adjustText import adjust_text
        ax.figure.canvas.draw()
        adjust_text(texts,ax=ax,x=frame.loc[valid,x].to_numpy(dtype=float),y=frame.loc[valid,y].to_numpy(dtype=float),expand=(1.15,1.3),arrowprops=dict(arrowstyle='-',color='#9CA3AF',lw=.65),iter_lim=400)
