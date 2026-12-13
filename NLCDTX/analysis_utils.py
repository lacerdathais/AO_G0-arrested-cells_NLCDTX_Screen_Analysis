from config import *
import numpy as np, pandas as pd, re, hashlib
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.covariance import LedoitWolf
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import average_precision_score
from itertools import product
from plot_style import apply_style, save, scatter_style, label_points
apply_style()
def table(x,out,name):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    x.to_csv(out / f'{name}.csv', index=False)
    return x

def read_result(folder, filename):
    path = ROOT / folder / filename
    if not path.is_file():
        raise FileNotFoundError(f'Missing prerequisite: {path}\nRun {folder}.ipynb in this project first. Project: {PROJECT_DIR}')
    return pd.read_csv(path)


def bh(x):
    a=np.asarray(x,float); r=np.full(a.shape,np.nan); ok=np.isfinite(a)
    if ok.any(): r[ok]=multipletests(a[ok],method='fdr_bh')[1]
    return r

def label(x):
    """Canonical treatment identities; preserve explicit free-DTX labels."""
    if pd.isna(x): return x
    x = re.sub(r"\s+", " ", str(x).strip()).replace("–", "-").replace("—", "-")
    aliases = {"non-treated": G0, "non-treated cells": G0,
               "dormant": G0, "g0": G0, "g0 arrested": G0,
               "g0-arrest": G0, "g0-arrested": G0,
               "vehicle": NLC, "non-dormant": PRO, "non dormant": PRO, "proliferative": PRO}
    if x.lower() in aliases: return aliases[x.lower()]
    controls = {v.lower(): v for v in ["DMSO", "Vehicle DMSO", "NegCon", "negative_control", "Control", "CTRL"]}
    if x.lower() in controls: return controls[x.lower()]
    if x.lower() in {"", "nan", "none"}: return x
    corrections = {"SodiumButirate": "SodiumButyrate", "Telmisartana": "Telmisartan",
                   "Propanollol": "Propranolol", "Propanolol": "Propranolol",
                   "Azitromicin": "Azithromycin", "Azitromycin": "Azithromycin",
                   "Quercetrin": "Quercitrin"}
    for old, new in corrections.items(): x = x.replace(old, new)
    m = re.fullmatch(r"(?i)NLC\s*[:_-]?\s*(?:DTX|DCX)(?:\s*\+\s*(.+))?", x)
    if m: return NLC + (" + " + m.group(1).strip() if m.group(1) else "")
    m = re.fullmatch(r"(?i)DCX\s*\+\s*(.+)", x)
    if m: return NLC + " + " + m.group(1).strip()
    m = re.fullmatch(r"(?i)DTX(?:\s*\+\s*(.+))?", x)
    if m: return "DTX" + (" + " + m.group(1).strip() if m.group(1) else "")
    if x.upper().startswith("NLC:"): return x
    return NLC + " + " + x if BARE_NAMES_ARE_NLC else x

def load(out):
    d=pd.read_csv(DATA); assert d[[LABEL,PLATE,WELL]].notna().all().all(),'Missing metadata'
    d['Original_label']=d[LABEL]; d[LABEL]=d[LABEL].map(label); d[PLATE]=d[PLATE].astype(str)
    table(d[[PLATE,WELL,'Original_label',LABEL]],out,'identity_audit')
    assert not d.duplicated([PLATE,WELL]).any(),'Duplicate wells: resolve upstream'
    d=d[d[LABEL].isin([G0,PRO,NLC])|d[LABEL].str.startswith('NLC:DTX + ')].reset_index(drop=True)
    missing = {G0, PRO, NLC} - set(d[LABEL])
    if missing:
        audit = pd.read_csv(out / 'identity_audit.csv')
        summary = audit.groupby(['Original_label', LABEL]).size().to_string()
        raise ValueError(f"Missing reference conditions: {sorted(missing)}\nOriginal -> mapped labels (well counts):\n{summary}")
    keys={'nucleicellcount','cellcount','nucleicount','countcells','countnuclei','cellscount','countcell','countnucleus'}
    counts=[c for c in d if re.sub('[^a-z0-9]','',c.lower()) in keys]
    count=COUNT or (counts[0] if len(counts)==1 else None)
    if count is None: raise ValueError(f'Set COUNT in config.py; candidates: {counts}')
    d[count]=pd.to_numeric(d[count],errors='coerce').replace([np.inf,-np.inf],np.nan)
    fs=[c for c in d.select_dtypes('number') if c not in counts+[count] and not c.startswith(('Metadata','Unnamed','ImageNumber','ObjectNumber','FileName','PathName')) and c not in ['Class','Cluster','Mapped_Cluster']]
    a=d[fs].replace([np.inf,-np.inf],np.nan); qc=pd.DataFrame({'feature':fs,'missing':a.isna().mean(),'sd':a.std()}).reset_index(drop=True); qc['retained']=(qc.missing<=MAX_MISSING)&(qc.sd>0); table(qc,out,'feature_qc'); fs=qc.loc[qc.retained,'feature'].tolist(); assert fs
    d[fs]=a[fs]; return d,fs,count

def paired(d,cols,t,ref):
    a=d[d[LABEL]==t].groupby(PLATE)[cols].mean(); b=d[d[LABEL]==ref].groupby(PLATE)[cols].mean(); ix=a.index.intersection(b.index); return (a.loc[ix]-b.loc[ix]).dropna()

def signs(n):
    if n<=13: return np.array(list(product([-1,1],repeat=n))),True
    return np.random.default_rng(SEED).choice([-1,1],(N_PERM,n)),False

def sign_test(a):
    a=np.asarray(a,float); n=len(a)
    if n<MIN_DAYS:return np.nan,np.nan
    s,exact=signs(n); null=np.abs(s@a/n); obs=abs(a.mean()); k=(null>=obs-1e-12).sum(); return (k/len(s) if exact else (k+1)/(len(s)+1)), ((obs-null.mean())/null.std() if null.std()>0 else np.nan)

def mult_test(a):
    n=len(a)
    if n<MIN_DAYS:return np.nan,np.nan,np.nan
    s,exact=signs(n); total=(a*a).sum(); ss=n*np.sum((s@a/n)**2,axis=1); f=ss/np.maximum(total-ss,1e-12)*(n-1); obs=n*np.sum(a.mean(0)**2); obs=obs/max(total-obs,1e-12)*(n-1); k=(f>=obs-1e-10).sum(); return obs,k/len(s) if exact else (k+1)/(len(s)+1),(obs-f.mean())/f.std() if f.std()>0 else np.nan

def morphology(d,fs):
    return d.dropna(subset=fs).copy().reset_index(drop=True)

def drugs(d):return sorted(x for x in d[LABEL].unique() if x.startswith('NLC:DTX + '))
def color(x):return COLORS.get(x,NEUTRAL)
def short(x):return x.replace('NLC:DTX + ','')


def pooled_g0_contrast(d, cols, t, ref=NLC):
    """Difference of equally weighted day-specific G0 contrasts; descriptive only."""
    a=paired(d,cols,t,G0); b=paired(d,cols,ref,G0)
    return a.mean()-b.mean(), len(a), len(b)
