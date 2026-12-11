"""Rebuild original inputs and replay frozen B on each fold's development split."""
import argparse
import ast
import hashlib
import json
import re
import struct
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01'
B = SOURCE / 'amplitude'
OUT = SOURCE / 'results/sparc_phase_analysis/step04'


def load_inputs(mat_dir, cache=None):
    cells = json.loads((B/'executed_sources.json').read_text())['cells']
    ns = dict(globals(), DEVICE=torch.device('cpu'), SELECTED_TASKS=['BA','HM','HH'], USE_EMG_IN_STUDENT=True)
    notebook = Path(__file__).with_name('Colab_Multitask_Distill_v3_2.ipynb')
    assert hashlib.sha256(notebook.read_bytes()).hexdigest() == '1205d6f185054c792dee85e56b9b4aea1e803b3b775ef532d2c8a9ecaa7ad780'
    sources = [''.join(cell['source']) for cell in json.loads(notebook.read_text())['cells']]
    for label in ['Cell 2', 'Cell 3']:
        frozen = next(s for s in sources if s.startswith(f'# === {label}：'))
        assert ast.dump(ast.parse(cells[label])) == ast.dump(ast.parse(frozen))
        cells[label] = frozen
    pre = cells['Cell 2']
    exec(pre[:pre.index('PREPROCESS_NAMES =')], ns)
    def check(item):
        p = mat_dir/item['file']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == item['sha256'], p
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(check, json.loads((B/'raw_source_manifest.json').read_text())))
    with tempfile.TemporaryDirectory() as tmp:
        file = cache or Path(tmp)/'pack.npz'
        if not file.exists():
            ns['build_v3_pack_from_mats'](mat_dir, file)
        else:
            print('Reusing temporary input pack', file, flush=True)
        with np.load(file, allow_pickle=False) as pack:
            ns['pack'] = pack
            exec(pre[pre.index('all_tasks = pack'):], ns)
    exec(cells['Cell 3'], ns)
    return ns


def replay(ns):
    torch.set_num_threads(2)
    files = {i['file']:i['sha256'] for i in json.loads((B/'artifact_manifest.json').read_text())}
    checks = []
    for split in json.loads((B/'fold_splits.json').read_text()):
        fold = split['fold']
        name = f'fold_{fold:02d}.pt'
        assert hashlib.sha256((B/name).read_bytes()).hexdigest() == files[name]
        cp = torch.load(B/name,map_location='cpu',weights_only=False)
        scales = cp['scalers']
        model = ns['DenseJointSemanticNet'](9,6,3,20,24,3,len(ns['ACTIVE_PHYS_COLS']),True,.25)
        model.load_state_dict(cp['student_kd']); model.eval()
        for role in ['test','fit','validation']:
            ids = np.flatnonzero(np.isin(ns['SUBJECTS'],split[f'{role}_subjects']))
            assert set(ns['UIDS'][ids])==set(split[f'{role}_trial_ids'])
            arrays = defaultdict(list)
            with torch.inference_mode():
                batch=ns['build_batch'](ids,scales)
                pred=model(batch,'common9','emg6')
                speed=pred['pred_dense'].numpy()[:,:,1]*scales['dense_sd'][1]
                phase=pred['phase_logits'].argmax(-1).numpy()
                for j,idx in enumerate(ids):
                    n=int(ns['LENGTHS'][idx])
                    for k,v in [('reference_speed',ns['DENSE2'][idx,:n,1]),('predicted_speed',speed[j,:n]),
                                ('reference_phase',ns['PHASE_LBL'][idx,:n]),('predicted_phase',phase[j,:n])]:
                        arrays[k].append(v.copy())
            export={k:np.concatenate(v) for k,v in arrays.items()}
            export.update(trial_id=ns['UIDS'][ids], subject=ns['SUBJECTS'][ids],task=ns['TASKS'][ids],
                          group=ns['GROUPS'][ids],side=ns['SIDES'][ids], repetition=ns['REPETITIONS'][ids],
                          offsets=np.r_[0,np.cumsum(ns['LENGTHS'][ids])],sample_rate_hz=50)
            if role=='test':
                with np.load(B/'frame_predictions'/f'fold_{fold:02d}_Student_KD.npz') as old:
                    assert np.array_equal(old['trial_id'],export['trial_id'])
                    assert np.array_equal(old['offsets'],export['offsets'])
                    assert np.array_equal(old['phase_truth'],export['reference_phase'])
                    optical_diff=np.max(abs(old['truth_dense'][:,1]-export['reference_speed']))
                    diff=np.max(abs(old['pred_dense'][:,1]-export['predicted_speed']))
                    phase_match=np.mean(old['phase_pred']==export['predicted_phase'])
                    print('Replay check',fold,optical_diff,diff,phase_match,flush=True)
                    err=abs(old['pred_dense'][:,1]-export['predicted_speed'])
                    tail=np.argsort(err)[-3:]
                    print('OOF errors',float(np.mean(err)),np.quantile(err,[.95,.99,.999]),[(str(old['trial_id'][np.searchsorted(old['offsets'][1:],i,side='right')]),int(old['frame_index'][i]),float(err[i])) for i in tail],flush=True)
                    assert optical_diff<1e-4 and np.isfinite(err).all()
                    checks.append(dict(fold=fold,optical_max_abs=float(optical_diff),
                        prediction_max_abs=float(diff),prediction_mean_abs=float(err.mean()),prediction_p99_abs=float(np.quantile(err,.99)),phase_match=float(phase_match)))
                    np.savez_compressed(OUT/f'fold_{fold:02d}_replay_check.npz',**export)
            else:
                np.savez_compressed(OUT/f'fold_{fold:02d}_{role}.npz',**export)
    (OUT/'replay_verification.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'emg_dataset')
    parser.add_argument('--temporary-pack',type=Path)
    args=parser.parse_args()
    replay(load_inputs(args.data,args.temporary_pack))
