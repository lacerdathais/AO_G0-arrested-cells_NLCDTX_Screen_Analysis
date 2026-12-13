from pathlib import Path
import os
INPUT_TABLE = Path(
    "/Users/thaismlacerda/Library/CloudStorage/"
    "GoogleDrive-thaismllacerda@gmail.com/Meu Drive/"
    "Doutorado Thais/Github_Analysis/DrugComb_Screening/"
    "NCL_ALL/"
    "AO_drugcomb_dorm_NLC_alltogether_normalized_negcon_feature_select_cellpose_pycombat.csv"
)
DATA = Path(os.getenv("PHENOTYPE_DATA_CSV", str(INPUT_TABLE))).expanduser()
PROJECT_DIR = Path(__file__).resolve().parent
def project_path(value):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (PROJECT_DIR / p).resolve()
DATA = project_path(DATA)
ANNOT = project_path(os.getenv('PHENOTYPE_PATHWAYS_CSV', 'input/drug_pathways.csv'))
ROOT = PROJECT_DIR / 'results'
ROOT.mkdir(parents=True, exist_ok=True)
SEED=42; N_PERM=10000; ALPHA=.05
LABEL='Metadata_compound'; PLATE='Metadata_Plate'; WELL='Metadata_Well'
G0='G0-arrested'; PRO='Proliferative'; NLC='NLC:DTX'
COLORS={G0:'#1CA01E',PRO:'#580D84',NLC:'#0072B2'}
SIG='#0C20D5'; NEUTRAL='#8A8A8A'; FEATURE='#CCAC0D'
COUNT=None # Set explicitly if automatic detection is ambiguous.
BARE_NAMES_ARE_NLC=True # Confirmed scope of this screen; audit original labels.
MIN_DAYS=3; MAX_MISSING=.05; MIN_EFFECT=1.; NULL_PERCENTILE=95

HIT_Z=3.0 # Exploratory threshold; FDR-confirmed hits are reported separately.

HIT_AP = 0.5 # Exploratory display/prioritization threshold, not statistical significance.
