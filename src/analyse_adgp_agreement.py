"""Reproduce the ADGP agreement, adjudication, and score statistics reported in Sections 3.3 and 6.

Inputs (same folder): scores_original_AK.xlsx, scores_original_DZ.xlsx, adjudication_sheet.xlsx,
theme_validation_sheet.xlsx, and, for the theme validation, data/input/paper_list-2026-03-28_labelled.csv
and src/paper_theme_assign.py from the repository.
Usage: python analyse_adgp_agreement.py [path/to/paper_list-2026-03-28_labelled.csv] [path/to/paper_theme_assign.py]
"""
import re, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

PRIMARY = ['Coscientist', 'ChemCrow', 'AI Scientist v2', 'ResearchAgent', 'Kosmos', 'InternAgent',
           'AgenticSciML', 'AgentRxiv', 'HeDA', 'ProtAgents', 'SR-Scientist']
SENSITIVITY = ['AI Scientist', 'Agent Laboratory', 'PaperQA', 'MiroThinker', 'Trehan & Chopra']
IND = ['L1a', 'L1b', 'L1c', 'L2a', 'L2b', 'L2c', 'L3a', 'L3b', 'L3c', 'L4a', 'L4b', 'L4c']

def load(f): return pd.read_excel(f, sheet_name='Scores')[['System', 'Indicator', 'Score']]

ak, dz = load('data/assessment/ADGP scoring sheet complete AK.xlsx'), load('data/assessment/ADGP scoring sheet complete DZ.xlsx')
both = ak.merge(dz, on=['System', 'Indicator'], suffixes=('_AK', '_DZ'))
prim = both[both.System.isin(PRIMARY)]
a, b = prim.Score_AK.values, prim.Score_DZ.values
print('--- Agreement before adjudication, primary sample (132 decisions) ---')
print('raw agreement, three levels: %.1f%%' % (100 * (a == b).mean()))
print('Cohen kappa, 0.5 counted as 0: %.2f' % cohen_kappa_score((a == 1).astype(int), (b == 1).astype(int)))
print('linearly weighted kappa, three levels: %.2f' % cohen_kappa_score((a * 2).astype(int), (b * 2).astype(int), weights='linear'))
print('decisions to adjudicate: primary %d, all sixteen %d' % ((a != b).sum(), (both.Score_AK != both.Score_DZ).sum()))

adj = pd.read_excel('data/assessment/ADGP adjudication sheet.xlsx')
final = ak.copy()
for _, r in adj.iterrows():
    final.loc[(final.System == r.System) & (final.Indicator == r.Indicator), 'Score'] = r['Adjudicated score']
M = final.pivot(index='System', columns='Indicator', values='Score')[IND]
M.to_csv('scores_adjudicated_matrix.csv')

def describe(names, partial, label):
    X = M.loc[names].replace(0.5, partial).values.astype(float)
    t = X.sum(1); n = len(t); sd = t.std(ddof=1)
    h = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
    p = X.mean(0); kr20 = (12 / 11) * (1 - (p * (1 - p)).sum() / t.var(ddof=0))
    rng = np.random.default_rng(1); boot = []
    for _ in range(5000):
        Y = X[rng.integers(0, n, n)]
        boot.append([Y[:, 1:3].mean(), Y[:, 3:6].mean(), Y[:, 6:9].mean(), Y[:, 9:12].mean()])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    print(f'--- {label} (n = {n}, partial evidence scored {partial}) ---')
    print('mean %.2f, SD %.2f, 95%% CI %.2f to %.2f, median %.1f, range %.1f to %.1f' % (t.mean(), sd, t.mean() - h, t.mean() + h, np.median(t), t.min(), t.max()))
    if partial == 0: print('KR-20 %.2f (population variances for items and totals); half SD %.2f items' % (kr20, sd / 2))
    for nm, sl, l, u in [('L1 incl. L1a', slice(0, 3), None, None), ('L1b and L1c', slice(1, 3), lo[0], hi[0]), ('L2', slice(3, 6), lo[1], hi[1]),
                         ('L3', slice(6, 9), lo[2], hi[2]), ('L4', slice(9, 12), lo[3], hi[3])]:
        s = '%-12s %5.1f%%' % (nm, 100 * X[:, sl].mean())
        if l is not None: s += '  (bootstrap 95%% interval %.0f to %.0f%%)' % (100 * l, 100 * u)
        print(s)

describe(PRIMARY, 0, 'Primary sample')
describe(PRIMARY, 0.5, 'Primary sample, sensitivity')
describe(PRIMARY + SENSITIVITY, 0, 'All sixteen systems')

# ---- theme validation ----
if len(sys.argv) > 2:
    src = open(sys.argv[2], encoding='utf8').read(); i = src.find('KEYWORDS = {'); j = src.find('\n}\n', i) + 2
    ns = {}; exec(src[i:j], ns); K = ns['KEYWORDS']
    L = pd.read_csv(sys.argv[1]); L = L[L.Label.isin(['Relevant', 'MA'])].reset_index(drop=True)
    L['Study ID'] = ['S%03d' % (k + 1) for k in range(len(L))]
    txt = (L.Title.fillna('') + ' ' + L.Abstract.fillna('')).str.lower()
    short = {'Agentic & multi-agent architectures': 'Agentic', 'Evaluation & benchmarking': 'Evaluation', 'Tool-mediated experimentation': 'Tool-mediated',
             'Knowledge infrastructure & retrieval': 'Knowledge', 'Surveys & roadmaps': 'Surveys', 'Hypothesis & idea generation': 'Hypothesis', 'Symbolic & formal discovery': 'Symbolic'}
    for k, v in K.items():
        L[short[k]] = txt.apply(lambda t: int(any(re.search(r'(?<![a-z0-9])' + re.escape(wd), t) for wd in v)))
    V = pd.read_excel('theme_validation_sheet.xlsx', sheet_name='Coding').merge(L, on='Study ID', suffixes=('_coded', '_keyword'))
    print('--- Theme validation (30 studies) ---'); ks = []
    for th in short.values():
        kap = cohen_kappa_score(V[th + '_coded'].astype(int), V[th + '_keyword']); ks.append(kap)
        print('%-14s kappa %.2f' % (th, kap))
    print('mean kappa %.2f' % np.mean(ks))