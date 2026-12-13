"""Feature-level interpretation; no changes to hit selection."""
from analysis_utils import *
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

UP, DOWN = '#B2182B', '#2166AC'
def feature_name(s):
    return str(s).replace('_',' ')
def family(s):
    match=re.search(r'AreaShape|Intensity|Texture|Granularity|Correlation|Neighbors|RadialDistribution',s,re.I)
    return match.group() if match else 'Other'
def safe_name(s):
    return re.sub(r'[^A-Za-z0-9_-]+','_',s)[:90]+'_'+hashlib.sha1(s.encode()).hexdigest()[:8]
def heatmaps(frame, treatments, out, prefix, value='effect', feature='feature', xlabel='Feature', center=True, chunk=24):
    if frame.empty or not treatments: return
    mat=frame.pivot(index=LABEL,columns=feature,values=value).reindex(treatments)
    mat=mat.dropna(axis=1,how='all')
    if mat.empty: return
    cols=sorted(mat.columns,key=lambda s:(family(s),s))
    lim=max(float(np.nanmax(np.abs(mat.to_numpy()))),1e-9)
    for k in range(0,len(cols),chunk):
        for j in range(0,len(mat),30):
            a=mat.loc[:,cols[k:k+chunk]].iloc[j:j+30]
            fig,ax=plt.subplots(figsize=(max(8,.55*len(a.columns)+3),max(3,.32*len(a)+2)))
            cmap=plt.get_cmap('RdBu_r' if center else 'Blues').copy(); cmap.set_bad('#E2E5E9')
            im=ax.imshow(a.to_numpy(dtype=float),aspect='auto',cmap=cmap,vmin=-lim if center else 0,vmax=lim)
            ax.set_xticks(range(len(a.columns)),[feature_name(x) for x in a.columns],rotation=55,ha='right',fontsize=10)
            ax.set_yticks(range(len(a)),[short(x) for x in a.index],fontsize=11)
            ax.set_title(prefix.replace('_',' ')); ax.set_xlabel(xlabel); fig.colorbar(im,ax=ax,label='Mean feature difference' if center else 'Mean absolute feature difference',shrink=.75)
            save(fig,out,f'{prefix}_{k//chunk+1:02d}_{j//30+1:02d}')
def feature_analysis(m,fs,treatments,out,paired_stats,pooled_stats,hits=False,top=8):
    out.mkdir(parents=True,exist_ok=True)
    treatments=list(treatments)
    daily=[]; summary=[]
    for t in treatments:
        for ref in [G0,NLC]:
            a=paired(m,fs,t,ref)
            for day,row in a.iterrows():
                daily.extend((t,ref,day,k,v) for k,v in row.items())
            for k in fs:
                x=a[k].to_numpy(); avg=x.mean() if len(x) else np.nan
                agreement=np.mean(np.sign(x)==np.sign(avg)) if len(x) and avg!=0 else np.nan
                summary.append((t,ref,k,len(x),avg,agreement))
    day=pd.DataFrame(daily,columns=[LABEL,'reference',PLATE,'feature','effect'])
    sm=pd.DataFrame(summary,columns=[LABEL,'reference','feature','days','effect','direction_agreement'])
    table(day,out,'feature_day_effects'); table(sm,out,'feature_day_summary')
    if not treatments: return
    for ref,tag in [(G0,'G0'),(NLC,'NLC_pooled_descriptive')]:
        f=pooled_stats[(pooled_stats.reference==ref)&pooled_stats[LABEL].isin(treatments)].copy()
        chosen=f.groupby('feature').effect.apply(lambda x:x.abs().mean()).dropna().nlargest(20).index
        heatmaps(f[f.feature.isin(chosen)],treatments,out,tag+'_top20_fingerprint',chunk=20)
        cat=f.assign(category=f.feature.map(family),abs_effect=f.effect.abs()).groupby([LABEL,'category'],as_index=False).abs_effect.mean()
        heatmaps(cat,treatments,out,tag+'_families',value='abs_effect',feature='category',xlabel='Feature family',center=False)
    f=paired_stats[(paired_stats.reference==G0)&paired_stats[LABEL].isin(treatments)]
    panels=[]
    for t in treatments:
        a=f[f[LABEL]==t].dropna(subset=['effect']); a=a.loc[a.effect.abs().nlargest(top).index].sort_values('effect')
        if not a.empty: panels.append((t,a))
    if not panels: return
    fig,axs=plt.subplots((len(panels)+1)//2,2,figsize=(19,4.4*((len(panels)+1)//2)),squeeze=False,layout='constrained')
    for ax,(t,a) in zip(axs.flat,panels):
        y=np.arange(len(a)); ax.barh(y,a.effect,color=np.where(a.effect>0,UP,DOWN),alpha=.75,height=.62)
        for i,(_,row) in enumerate(a.iterrows()):
            vals=day.loc[(day[LABEL]==t)&(day.reference==G0)&(day.feature==row.feature),'effect'].to_numpy()
            ax.scatter(vals,np.full(len(vals),i),s=20,c='#333333',edgecolors='white',linewidths=.5,zorder=4)
        ax.set_yticks(y,[feature_name(k)+(' *' if np.isfinite(q) and q<ALPHA else '') for k,q in zip(a.feature,a.q)],fontsize=9)
        ax.axvline(0,color='#888888',lw=.8); ax.set(title=short(t),xlabel='Day-matched feature difference')
    for ax in list(axs.flat)[len(panels):]: ax.set_visible(False)
    fig.suptitle('Top feature alterations vs G0 · dots: experimental days · * FDR < 0.05')
    save(fig,out,'hits_top_features_multipanel')

def proliferative_features(m,fs,treatments,out):
    rows=[]; panels=[]
    for t in treatments:
        a=paired(m,fs,t,G0); b=paired(m,fs,PRO,G0); ix=a.index.intersection(b.index)
        if not len(ix): continue
        x=a.loc[ix].mean(); y=b.loc[ix].mean()
        rows.extend((t,k,len(ix),x[k],y[k],x[k]-y[k]) for k in fs)
        keys=x.abs().nlargest(8).index; panels.append((t,x.loc[keys],y.loc[keys],len(ix)))
    table(pd.DataFrame(rows,columns=[LABEL,'feature','shared_days','treatment_effect','proliferative_effect','difference']),out,'proliferative_feature_comparison')
    if not panels: return
    fig,axs=plt.subplots((len(panels)+1)//2,2,figsize=(19,4.4*((len(panels)+1)//2)),squeeze=False,layout='constrained')
    for ax,(t,x,y,n) in zip(axs.flat,panels):
        pos=np.arange(len(x)); ax.barh(pos-.18,x,height=.34,color=SIG,label='Treatment'); ax.barh(pos+.18,y,height=.34,color=COLORS[PRO],label='Proliferative')
        ax.set_yticks(pos,[feature_name(k) for k in x.index],fontsize=9); ax.invert_yaxis(); ax.axvline(0,color='#888888',lw=.8); ax.set(title=f'{short(t)} · {n} shared days',xlabel='Difference vs G0'); ax.legend(fontsize=9)
    for ax in list(axs.flat)[len(panels):]: ax.set_visible(False)
    save(fig,out,'hits_proliferative_comparison_multipanel')

# Compact publication figures. Selection is visual only.
def pretty(t):
    return short(t).replace('AmlodipineBesylate','Amlodipine besylate')

def matrix_plot(mat,out,name,lim,center=True,stars=None):
    fig,ax=plt.subplots(figsize=(max(7,.48*len(mat.columns)+3),max(3,.48*len(mat)+2)))
    cmap=plt.get_cmap('RdBu_r' if center else 'Blues').copy(); cmap.set_bad('#DADDE2')
    im=ax.imshow(mat.to_numpy(float),aspect='auto',cmap=cmap,vmin=-lim if center else 0,vmax=lim)
    ax.set_xticks(range(len(mat.columns)),[feature_name(k) for k in mat.columns],rotation=55,ha='right',fontsize=9)
    ax.set_yticks(range(len(mat)),[pretty(t) for t in mat.index]); ax.set_title(name.replace('_',' '))
    if stars is not None:
        for i,j in zip(*np.where(stars.reindex_like(mat).to_numpy(float)<ALPHA)): ax.text(j,i,'*',ha='center',va='center',color='black')
    fig.colorbar(im,ax=ax,extend='both' if center else 'max',label='Feature difference (input units; clipped display)' if center else ('Cross-day directional agreement' if 'direction_agreement' in name else 'Mean absolute difference')); save(fig,out,name)

def feature_analysis(m,fs,treatments,out,paired_stats,pooled_stats,hits=False,top=15):
    out.mkdir(parents=True,exist_ok=True)
    if not treatments: print('No selected hits.'); return
    daily=[]
    for t in treatments:
        for ref in [G0,NLC]:
            for day,row in paired(m,fs,t,ref).iterrows(): daily.extend((t,ref,day,k,v) for k,v in row.items())
    day=table(pd.DataFrame(daily,columns=[LABEL,'reference',PLATE,'feature','effect']),out,'feature_day_effects')
    sm=day.groupby([LABEL,'reference','feature']).effect.agg(['mean','size']).reset_index(); sm['agreement']=day.groupby([LABEL,'reference','feature']).effect.apply(lambda x:np.mean(np.sign(x)==np.sign(x.mean())) if x.mean()!=0 else 0).to_numpy(); table(sm,out,'feature_day_summary')
    f=pooled_stats[pooled_stats[LABEL].isin(treatments)]
    mats={ref:f[f.reference==ref].pivot(index=LABEL,columns='feature',values='effect').reindex(treatments) for ref in [G0,NLC]}
    g=mats[G0]; consistency=sm[sm.reference==G0].pivot(index=LABEL,columns='feature',values='agreement').reindex_like(g)
    # Equalize each hit's contribution to visual feature selection; retain actual effect units in plots.
    strength=g.abs().div(g.abs().max(axis=1).replace(0,np.nan),axis=0); score=(strength*consistency).mean().sort_values(ascending=False)
    corr=m[fs].corr().abs(); chosen=[]
    for k in score.dropna().index:
        if all(not (corr.loc[k,j]>.90) for j in chosen): chosen.append(k)
        if len(chosen)>=top: break
    if not chosen:return
    table(pd.DataFrame({'feature':chosen,'visual_score':score.loc[chosen].values}),out,'representative_features')
    lim=max(float(np.nanpercentile(np.abs(np.concatenate([v.reindex(columns=chosen).to_numpy().ravel() for v in mats.values()])),95)),1e-9)
    for ref,tag in [(G0,'G0'),(NLC,'NLC_descriptive')]:
        q=paired_stats[paired_stats.reference==G0].pivot(index=LABEL,columns='feature',values='q') if ref==G0 else None
        matrix_plot(mats[ref].reindex(columns=chosen),out,tag+'_representative_fingerprint',lim,stars=q)
    cats={ref:v.T.groupby([family(k) for k in v.columns]).apply(lambda x:x.abs().mean()).T for ref,v in mats.items()}
    lim=max(float(np.nanmax([v.max().max() for v in cats.values()])),1e-9)
    for ref,tag in [(G0,'G0'),(NLC,'NLC_descriptive')]: matrix_plot(cats[ref],out,tag+'_families',lim,False)
    # One compact consistency matrix: fraction of matched days agreeing with mean direction.
    matrix_plot(consistency.reindex(columns=chosen),out,'G0_direction_agreement',1,False)

def proliferative_features(m,fs,treatments,out):
    rows=[]
    for t in treatments:
        a=paired(m,fs,t,G0); b=paired(m,fs,PRO,G0); ix=a.index.intersection(b.index)
        if len(ix):
            x=a.loc[ix].mean(); y=b.loc[ix].mean(); rows.extend((t,k,len(ix),x[k],y[k],x[k]-y[k]) for k in fs)
    df=table(pd.DataFrame(rows,columns=[LABEL,'feature','shared_days','treatment_effect','proliferative_effect','difference']),out,'proliferative_feature_comparison')
    if df.empty:return
    if not (out/'representative_features.csv').exists(): return
    keys=pd.read_csv(out/'representative_features.csv').feature.tolist(); x=df.pivot(index=LABEL,columns='feature',values='treatment_effect').reindex(index=treatments,columns=keys); y=df.pivot(index=LABEL,columns='feature',values='proliferative_effect').reindex_like(x)
    lim=max(float(np.nanpercentile(np.abs(np.r_[x.to_numpy().ravel(),y.to_numpy().ravel()]),95)),1e-9)
    fig,axs=plt.subplots(2,1,figsize=(max(8,.55*len(keys)+3),max(6,.7*len(treatments)+4)),sharex=True)
    for ax,mat,title in zip(axs,[x,y],['Treatment vs G0','Proliferative vs G0 (same days)']):
        cmap=plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#DADDE2'); im=ax.imshow(mat,aspect='auto',cmap=cmap,vmin=-lim,vmax=lim); ax.set_yticks(range(len(mat)),[pretty(t) for t in mat.index]); ax.set_title(title)
    axs[-1].set_xticks(range(len(keys)),[feature_name(k) for k in keys],rotation=55,ha='right',fontsize=9); fig.colorbar(im,ax=axs.tolist(),extend='both',label='Feature difference'); save(fig,out,'proliferative_comparison')

def hit_overview(r,ordered,out):
    p=read_result('02_Phenotypic_Profiling','pca_coordinates.csv'); fig,ax=plt.subplots(figsize=(8,5)); p['hit']=p[LABEL].isin(ordered)
    for _,row in p.iterrows(): ax.scatter(row.PC1,row.PC2,color=COLORS.get(row[LABEL],SIG if row.hit else NEUTRAL),alpha=1 if row.hit or row[LABEL] in COLORS else .4)
    label_points(ax,p,'PC1','PC2',p.hit,LABEL,pretty)
    for _,row in p[p[LABEL].isin(COLORS)].iterrows(): ax.annotate(row[LABEL],(row.PC1,row.PC2),color=COLORS[row[LABEL]],xytext=(5,5),textcoords='offset points')
    var=read_result('02_Phenotypic_Profiling','pca_variance.csv').explained_variance; ax.set(xlabel=f'PC1 ({var.iloc[0]:.1%})',ylabel=f'PC2 ({var.iloc[1]:.1%})'); save(fig,out,'hit_labelled_PCA')
    if not ordered:return
    daily=read_result('03_Hit_Selection_and_Biological_Relevance/cellular_response','daily_effects.csv'); fig,axs=plt.subplots(1,2,figsize=(10,4.5),sharex=True,sharey=True)
    for ax,ref in zip(axs,[G0,NLC]):
        g=r[r.reference==ref].set_index(LABEL).reindex(ordered); yy=np.arange(len(g)); ax.scatter(g.effect,yy,color=COLORS[ref],marker='D',zorder=3)
        if ref==G0:
            for i,t in enumerate(ordered):
                v=daily[(daily.reference==G0)&(daily[LABEL]==t)].effect; ax.scatter(v,np.full(len(v),i),color=NEUTRAL,s=20,alpha=.6)
        ax.axvline(0,color=NEUTRAL,ls='--'); ax.set(title=ref+(' (descriptive)' if ref==NLC else ' (matched)'),xlabel='Normalized count difference'); ax.set_yticks(yy,[pretty(t) for t in ordered])
    axs[0].invert_yaxis(); save(fig,out,'hit_count_summary')
