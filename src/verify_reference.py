"""Validate the archive without fitting any machine-learning models."""
from pathlib import Path
from io import BytesIO
import json
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef, recall_score, roc_auc_score

root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root/'data/emi_reproducibility_data_v1.0.0.zip') as z:
    if z.testzip() is not None:
        raise ValueError("Data archive CRC check failed.")
    raw=pd.read_csv(BytesIO(z.read('raw/emc_materials_dataset.csv')))
    split=pd.read_csv(BytesIO(z.read('processed/holdout_split.csv')))
    processed=pd.read_csv(BytesIO(z.read('processed/emi_descriptors_and_labels.csv')))
audit=json.loads((root/'docs/verification.json').read_text())
assert len(raw)==89093
filtered=raw.loc[raw.energy_above_hull < 0.1].copy()
label=np.where((filtered.band_gap < .1) | (filtered.total_magnetization > 5),1,0)
np.testing.assert_array_equal(processed['material_id'], filtered.material_id)
np.testing.assert_array_equal(processed['emi_candidate'],label)
np.testing.assert_array_equal(processed['source_row_index_0based'],filtered.index)
assert len(filtered)==52442 and int((label==0).sum())==3328
expected=filtered.assign(emi_candidate=label)
expected['density_volume_ratio']=expected['density']/expected['volume']
expected['stability_index']=expected['formation_energy_per_atom']/(expected['energy_above_hull']+1e-6)
expected['energy_density']=expected['formation_energy_per_atom']*expected['density']
expected['volume_energy']=expected['volume']*expected['formation_energy_per_atom']
np.testing.assert_allclose(processed[audit['predictors']].to_numpy(),expected[audit['predictors']].to_numpy(),rtol=1e-12,atol=1e-12)
tr,te=train_test_split(filtered.index,test_size=.2,random_state=42)
assert split.query("partition == 'train'")['source_row_index_0based'].tolist()==list(tr)
assert split.query("partition == 'test'")['source_row_index_0based'].tolist()==list(te)
pred=pd.read_csv(root/'results/supporting/holdout_predictions.csv')
assert pred['material_id'].tolist()==filtered.loc[te,'material_id'].tolist()
assert pred['candidate_label'].tolist()==expected.loc[te,'emi_candidate'].tolist()
metrics=pd.read_csv(root/'results/tables/Table_4_class_weighted_sensitivity_full_precision.csv')
y=pred['candidate_label'].to_numpy()
count=0
for _,r in metrics.iterrows():
    p=f"{r['model']} | {r['fit']} | "
    scores=pred[p+'class 0 score']
    guess=pred[p+'prediction']
    actual=[average_precision_score(1-y,scores),balanced_accuracy_score(y,guess),matthews_corrcoef(y,guess),recall_score(1-y,1-guess),roc_auc_score(1-y,scores)]
    np.testing.assert_allclose(actual,[r[k] for k in ['ap','balanced_accuracy','mcc','minority_recall','roc_auc']],atol=1e-12,rtol=1e-12)
    count += 5
print(f"PASS: {len(raw):,} source rows; {len(filtered):,} retained; {len(te):,} ordered holdout rows; {count} saved metrics reproduced.")
