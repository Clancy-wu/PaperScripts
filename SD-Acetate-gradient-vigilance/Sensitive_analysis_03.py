from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from brainspace.gradient import GradientMaps

# Paths
GSP_FC = Path('/home/clancy/ssd/Periodic_analysis/gradient_v13_output/group_fc.npy')
GSP_ATLAS_TSV = Path('/home/clancy/TemplateFlow/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_atlas-Schaefer2018_desc-400Parcels7Networks_dseg.tsv')
SD_FC_DIR = Path('/home/clancy/ssd/Acetate/NetFunc_Yeo400')
SD_ATLAS_TSV = Path('tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-400Parcels7Networks_dseg.tsv')
OUT = Path('Sensitive_analysis')
OUT.mkdir(exist_ok=True)
n_components = 6
gradient_names = [f'G{i+1}' for i in range(n_components)]

# GSP reference gradients
lab = pd.read_csv(GSP_ATLAS_TSV, sep='\t').rename(columns={'index': 'roi', 'name': 'label'})
lab = lab.loc[lab.roi.between(1, 400), ['roi', 'label']].sort_values('roi')
lab['network'] = lab.label.str.split('_').str[2]
fc = np.load(GSP_FC).astype(np.float64)
np.fill_diagonal(fc, 0)
gm = GradientMaps(n_components=n_components, approach='dm', kernel='normalized_angle', random_state=20261126)
gm.fit(fc, sparsity=.9, alpha=.5, diffusion_time=0)
g = gm.gradients_.copy()
for j, n in enumerate(['Default', 'Vis', 'Cont']):
    if g[lab.network == n, j].mean() < g[lab.network != n, j].mean():
        g[:, j] *= -1

# Match GSP parcels to SD atlas order
network_info = pd.read_csv(SD_ATLAS_TSV, sep='\t')
network_info = network_info.loc[network_info['index'].between(1, 400)].sort_values('index')
reference = pd.DataFrame(g, index=lab.label, columns=gradient_names).loc[network_info['name']].to_numpy()
pd.DataFrame(reference, columns=gradient_names).to_csv(OUT / 'Sensitive_analysis_03_reference_gradients.csv', index=False)

# Align individual 36P gradients to the GSP reference
subjects = sorted(pd.read_csv('gradient_df.csv', usecols=['subject']).subject.unique())
tables = []
for subject in subjects:
    for run, time in [('01', 'Before'), ('02', 'After')]:
        fc = np.loadtxt(SD_FC_DIR / f'PearCorZ_{subject}_{run}.txt')
        np.fill_diagonal(fc, 0)
        model = GradientMaps(n_components=n_components, approach='dm', kernel='normalized_angle', alignment='procrustes', random_state=1234)
        model.fit(fc, sparsity=.9, reference=reference)
        table = pd.DataFrame(model.aligned_, columns=gradient_names)
        table.insert(0, 'roi', network_info['index'].to_numpy())
        table.insert(0, 'time', time)
        table.insert(0, 'subject', subject)
        tables.append(table)

# Network labels
networks = {'Vis': 'Visual', 'SomMot': 'Somatomotor', 'DorsAttn': 'Dorsal Attention',
            'SalVentAttn': 'Ventral Attention', 'Limbic': 'Limbic',
            'Cont': 'Frontoparietal', 'Default': 'Default'}
network_info['network'] = network_info['name'].str.split('_').str[2].map(networks)
gradient_df = pd.concat(tables, ignore_index=True).merge(network_info, left_on='roi', right_on='index', how='left')
gradient_df.to_csv(OUT / 'Sensitive_analysis_03_gradient_df.csv', index=False)
