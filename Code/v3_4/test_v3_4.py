"""Synthetic/code/provenance checks; no research training or optimizer updates."""
import ast
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
from sklearn.model_selection import StratifiedKFold

import augmentation as aug
import experiment_io as io
import physical_losses as physics
from diagnostics import validation_metrics
from build_notebook import BASE_SHA256,build

HERE=Path(__file__).resolve().parent


def notebook_sources():
    return ["".join(c["source"]) for c in json.loads((HERE/"Colab_Multitask_Distill_v3_4.ipynb").read_text())["cells"]]


def ns_notebook():
    ns=dict(vars(io));ns.update(vars(physics));ns.update(vars(aug))
    ns.update(np=np,pd=pd,nn=nn,random=random,HZ=50,DEVICE=torch.device("cpu"),
        validation_metrics=validation_metrics,pack_padded_sequence=pack_padded_sequence,
        pad_packed_sequence=pad_packed_sequence,StratifiedKFold=StratifiedKFold)
    for s in notebook_sources()[1:]:
        nodes=[n for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        if nodes:exec(compile(ast.Module(body=nodes,type_ignores=[]),"<v34-test>","exec"),ns)
    return ns


def batch_fixture():
    rng=np.random.default_rng(190)
    x=rng.uniform(.05,2.5,(3,12,6)).astype(np.float32)
    lengths=np.array([12,9,6]);valid=np.arange(12)[None,:]<lengths[:,None];x[~valid]=0
    cols=["duration_s",*aug.GAIN_PHYS_COLS,"emg_vaf_k1_crosstask"]
    med=np.zeros(6,np.float32);mu=np.arange(6,dtype=np.float32)/10;sd=np.arange(6,dtype=np.float32)+1
    raw=np.array([[2,*aug.trial_emg_features(x[i,:lengths[i]]).values(),.66] for i in range(3)],np.float32)
    batch=dict(emg6=torch.from_numpy(x),emg12=torch.zeros(3,12,12),common9=torch.ones(3,12,9),
        optical15=torch.ones(3,12,15),phys=torch.from_numpy((raw-mu)/sd),lengths=torch.from_numpy(lengths),
        valid=torch.from_numpy(valid),task_id=torch.arange(3),dense_scaled=torch.ones(3,12,2),
        dense_raw=np.ones((3,12,2),np.float32),y_trial_z=torch.ones(3,3),y_trial_raw=np.ones((3,3),np.float32),
        phase_lbl=torch.tensor([[0]*4+[1]*4+[2]*4]*3))
    return batch,dict(phys=(med,mu,sd),dense_sd=np.ones(2,np.float32),y_trial=(np.zeros(3,np.float32),np.ones(3,np.float32))),cols


def make_view(batch,scalers,cols,config=None,**kw):
    opts=dict(run_id="r01",fold=1,seed=3201,epoch=1,config=config or aug.gain_protocol(1))
    opts.update(kw)
    return aug.make_student_gain_view(batch,["a","b","c"],["a","b","c"],scalers,cols,**opts)


def assert_same(a,b):
    assert a.keys()==b.keys()
    for k in a:
        if torch.is_tensor(a[k]):assert torch.equal(a[k],b[k]),k
        else:assert np.array_equal(a[k],b[k],equal_nan=True),k


@pytest.mark.parametrize("config",[aug.gain_protocol(0),aug.gain_protocol(1,1,1)])
def test_identity_is_exact_and_does_not_alias(config):
    batch,scalers,cols=batch_fixture();old=copy.deepcopy(batch)
    view,logs=make_view(batch,scalers,cols,config)
    assert_same(view,batch);assert_same(batch,old)
    for k,v in view.items():
        if torch.is_tensor(v):assert v.data_ptr()!=batch[k].data_ptr()
        elif isinstance(v,np.ndarray):assert not np.shares_memory(v,batch[k])
    assert all(r["gain_BB"]==1 and r["clip_count"]==0 for r in logs)


def test_gain_constant_in_time_and_clipping_padding_and_labels():
    batch,scalers,cols=batch_fixture();old=copy.deepcopy(batch)
    batch["emg6"][0,:12]=2.5;old=copy.deepcopy(batch)
    view,logs=make_view(batch,scalers,cols)
    for i,row in enumerate(logs):
        length=int(batch["lengths"][i]);g=np.array([row[f"gain_{n}"] for n in aug.GAIN_CHANNELS],np.float32)
        assert np.all((g>=.9)&(g<=1.1))
        expected=np.clip(batch["emg6"][i,:length].numpy()*g[None,:],0,2.5)
        np.testing.assert_array_equal(view["emg6"][i,:length].numpy(),expected)
        assert row["clip_count"]==int((batch["emg6"][i,:length].numpy()*g>2.5).sum())
        assert torch.equal(view["emg6"][i,length:],batch["emg6"][i,length:])
    for k in batch.keys()-{"emg6","phys"}:assert_same({k:view[k]},{k:batch[k]})
    assert_same(batch,old)


def test_compact_statistics_match_frozen_formulas_and_reference_is_fixed():
    batch,scalers,cols=batch_fixture();view,_=make_view(batch,scalers,cols)
    ns=ns_notebook()
    for i,length in enumerate(batch["lengths"]):
        x=view["emg6"][i,:int(length)].numpy();f=aug.trial_emg_features(x)
        assert f["emg_vaf_k1_6ch"]==pytest.approx(ns["_exact_rank1_vaf"](x.T),abs=1e-12)
        for name,val in f.items():
            col=cols.index(name)
            expected=(val-scalers["phys"][1][col])/scalers["phys"][2][col]
            assert float(view["phys"][i,col])==pytest.approx(expected,abs=1e-7)
    assert torch.equal(view["phys"][:,0],batch["phys"][:,0])
    assert torch.equal(view["phys"][:,-1],batch["phys"][:,-1])


def test_zero_and_short_envelopes_impute_vaf_with_frozen_median():
    batch,scalers,cols=batch_fixture();batch["emg6"].zero_();view,_=make_view(batch,scalers,cols)
    assert torch.isfinite(view["phys"]).all()
    assert np.isnan(aug.trial_emg_features(np.zeros((4,6),np.float32))["emg_vaf_k1_6ch"])


@pytest.mark.parametrize("role",["validation","test","readout"])
def test_fit_only_enforcement(role):
    b,s,c=batch_fixture()
    with pytest.raises(ValueError,match="fit trials"):make_view(b,s,c,role=role)


def test_cross_fold_parent_is_rejected():
    b,s,c=batch_fixture()
    with pytest.raises(ValueError,match="fit trials"):
        aug.make_student_gain_view(b,["a","b","test"],["a","b","c"],s,c,"r",1,3201,1,aug.gain_protocol())


def test_rng_isolation_and_order_independent_replay():
    b,s,c=batch_fixture();np.random.seed(31);random.seed(32);torch.manual_seed(33)
    before=(copy.deepcopy(np.random.get_state()),random.getstate(),torch.get_rng_state().clone())
    view,logs=make_view(b,s,c)
    after=(np.random.get_state(),random.getstate(),torch.get_rng_state())
    assert before[0][0]==after[0][0] and np.array_equal(before[0][1],after[0][1]) and before[0][2:]==after[0][2:]
    assert before[1]==after[1] and torch.equal(before[2],after[2])
    replay,again=make_view(b,s,c);assert logs==again;assert_same(view,replay)
    order=[2,0,1];bb={k:(v[order] if (torch.is_tensor(v) or isinstance(v,np.ndarray)) else v) for k,v in b.items()}
    shuffled,records=aug.make_student_gain_view(bb,["c","a","b"],["a","b","c"],s,c,"r01",1,3201,1,aug.gain_protocol(1))
    assert {r["parent_trial_id"]:r for r in logs}=={r["parent_trial_id"]:r for r in records}
    assert torch.equal(shuffled["emg6"][np.argsort(order)],view["emg6"])
    other,_=make_view(b,s,c,epoch=2);assert not torch.equal(other["emg6"],view["emg6"])


def test_predeclared_probability_distribution():
    rows=[aug.gain_parameters("r01",1,3201,1,str(i),aug.gain_protocol()) for i in range(3000)]
    assert .46<np.mean([r[0] for r in rows])<.54
    assert np.std(np.array([r[1] for r in rows if r[0]]),axis=0).min()>.05


def test_standalone_sources_build_deterministically_and_freeze_old_versions():
    frozen=HERE.parent/"v3_2/Colab_Multitask_Distill_v3_2.ipynb"
    assert hashlib.sha256(frozen.read_bytes()).hexdigest()==BASE_SHA256
    path=HERE/"Colab_Multitask_Distill_v3_4.ipynb";before=path.read_bytes();build();assert path.read_bytes()==before
    sources=notebook_sources();old=json.loads(frozen.read_text())
    for prefix in ("# === Cell 2：","# === Cell 3："):
        assert next(s for s in sources if s.startswith(prefix))==next("".join(c["source"]) for c in old["cells"] if "".join(c["source"]).startswith(prefix))
    for name in ("experiment_io.py","augmentation.py","physical_losses.py","diagnostics.py"):assert (HERE/name).read_text() in sources
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"]=="code":ast.parse("".join(cell["source"]));assert cell["outputs"]==[] and cell["execution_count"] is None
    source=next(s for s in sources if s.startswith("# === Cell 4："))
    workflow=(HERE/"workflow.py").read_text();head,tail=workflow.split("        # __V34_EXPORT_TAIL__")
    assert head in source and tail in source
    ns=ns_notebook();tree=ast.parse(source)
    names=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="LOGIC_NAMES" for t in n.targets))
    assert len(io.audit_code_hash(ns,names))==64


def test_primary_augmented_teacher_reconstruction_and_validation_clean():
    source=next(s for s in notebook_sources() if s.startswith("# === Cell 4："))
    fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="train_one_model")
    calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    model_inputs=[ast.unparse(n.args[0]) for n in sorted(calls,key=lambda n:n.lineno) if n.func.id=="model"]
    assert model_inputs==["student_batch","batch","val_batch"]
    assert [ast.unparse(n.args[0]) for n in calls if n.func.id=="teacher"]==["batch"]
    assert source.count("trained=train_one_model(")==0 # Orchestrator uses student=, not a second teacher/direct fit.
    assert source.count("student=train_one_model(")==1
    monitor=next(n.value for n in ast.walk(fn) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="val_loss" for t in n.targets))
    assert all(k in ast.unparse(monitor) for k in ["v_dns","v_ph","v_tr"]) and "v_macro" not in ast.unparse(monitor)
    assert "te_idx" not in ast.unparse(fn)


def training_stats():return dict(history=[dict(epoch=1,val_loss=.2)],best_epoch=1,epochs_ran=1,best_val=.2)


def workflow_fixture(tmp_path):
    ns=ns_notebook();torch.manual_seed(1)
    initial=[nn.Linear(2,1) for _ in range(4)]
    reference={k:nn.Linear(2,1).state_dict() for k in ("teacher","student_direct","student_kd","projector")}
    reference["training"]={k:training_stats() for k in ("Teacher","Student_Direct","Student_KD")}
    spec=dict(fold=1,fit_subjects=["HS01"],validation_subjects=["ST01"],test_subjects=["HS02"],
        fit_trial_ids=["a","b"],validation_trial_ids=["c"],test_trial_ids=["d"])
    ns.update(load_b_reference=lambda *a:reference,make_models=lambda *a:tuple(copy.deepcopy(m) for m in initial),
        REFERENCE_INFO={},REFERENCE_SEED=3201,STUDENT_SEED=3201,OUT_DIR=tmp_path,
        SUBJECTS=np.array(["HS01","HS01","ST01","HS02"]),N_FOLDS=5,STUDENT_EPOCHS=65,
        t_emg_key="emg6",s_emg_key="emg6",RESUME_FROM_CHECKPOINT=True,clean_diagnostic=lambda *a:None)
    return ns,reference,initial,spec


def test_B_reference_and_restored_fold_never_train(tmp_path):
    ns,ref,initial,spec=workflow_fixture(tmp_path)
    ns["train_one_model"]=lambda *a,**k:pytest.fail("Reference must never train")
    scalers={"dense_sd":np.ones(2)}
    out=ns["v34_load_fold"]("B_ref",spec,scalers,{"id":1})
    assert out[-1] is False and io.states_equal(out[2].state_dict(),ref["student_kd"])
    restored=ns["v34_load_fold"]("B_ref",spec,scalers,{"id":1})
    assert not restored[-1]
    with pytest.raises(ValueError,match="identity"):
        ns["v34_load_fold"]("B_ref",spec,scalers,{"id":2})


def test_gain_fresh_initialization_single_fit_restore_and_log_integrity(tmp_path):
    ns,ref,initial,spec=workflow_fixture(tmp_path);calls=[]
    def fake_trainer(student,*args,**kwargs):
        calls.append(1)
        assert io.states_equal(student.state_dict(),initial[2].state_dict())
        assert io.states_equal(kwargs["teacher"].state_dict(),ref["teacher"])
        assert not kwargs["teacher"].training and not any(p.requires_grad for p in kwargs["teacher"].parameters())
        student.audit_training=training_stats()
        rows=[dict(parent_trial_id=t,epoch=1,fold=1) for t in ["a","b"]]
        io.audit_write_csv(tmp_path/"augmentation/fold_01/epoch_001.csv",rows)
        return student
    ns["train_one_model"]=fake_trainer;scalers={"dense_sd":np.ones(2)}
    out=ns["v34_load_fold"]("EMG_gain",spec,scalers,{"id":1});assert out[-1] and calls==[1]
    again=ns["v34_load_fold"]("EMG_gain",spec,scalers,{"id":1});assert not again[-1] and calls==[1]
    path=tmp_path/"augmentation/fold_01/epoch_001.csv";path.write_text(path.read_text()+"a,1,1\n")
    with pytest.raises(ValueError,match="coverage"):ns["v34_load_fold"]("EMG_gain",spec,scalers,{"id":1})
    assert calls==[1]


def reference_fixture(path):
    path.mkdir();config=dict(LR=.0015,AMP_WEIGHT=.1,CONS_WEIGHT=0);env=dict(torch="same",gpu="NVIDIA L4")
    folds=[dict(fold=1,validation_subjects=["HS01","ST01"])]
    payload=dict(arm="amplitude",config=config,environment=env,data_sha256="data",cache_sha256="cache",protocol_sha256="p",logic_sha256="l",executed_cells_sha256="c")
    manifest=dict(schema="bme3201-v3.2-audit-1",payload=payload,sha256=io.audit_hash(payload));io.audit_write_json(path/"experiment_manifest.json",manifest)
    io.audit_write_json(path/"fold_splits.json",folds)
    io.audit_write_json(path/"executed_sources.json",dict(cells={"Cell 2":"x=2","Cell 3":"x=3","Cell 4":"x=4"}))
    scales=dict(dense_sd=np.ones(2));data=dict(schema="bme3201-v3.2-audit-1",identity=dict(experiment_sha256=manifest["sha256"],protocol_sha256="p",fold_sha256=io.audit_hash(folds[0]),fold=1,data_sha256="data",cache_sha256="cache",executed_logic_sha256="l",executed_cells_sha256="c"),scalers=scales,training={k:training_stats() for k in ("Teacher","Student_Direct","Student_KD")})
    for key in ("teacher","student_direct","student_kd","projector"):data[key]=nn.Linear(2,1).state_dict()
    file=path/"fold_01.pt";torch.save(data,file)
    io.audit_write_json(path/"artifact_manifest.json",[dict(file=file.name,bytes=file.stat().st_size,sha256=io.audit_file_hash(file))])
    io.audit_write_json(path/"COMPLETED.json",dict(experiment_sha256=manifest["sha256"],artifact_manifest_sha256=io.audit_file_hash(path/"artifact_manifest.json")))
    return config,env,folds,scales


@pytest.mark.parametrize("changed",[None,"config","environment","data","cache","folds","source","training_source","tamper"])
def test_strict_B_reuse(tmp_path,changed):
    path=tmp_path/"amplitude";config,env,folds,scalers=reference_fixture(path)
    raw,cache,source,train="data","cache","x=3",hashlib.sha256(b"x=4").hexdigest()
    if changed=="config":config=dict(config,AMP_WEIGHT=.05)
    elif changed=="environment":env=dict(env,torch="different")
    elif changed=="data":raw="different"
    elif changed=="cache":cache="different"
    elif changed=="folds":folds=[dict(fold=2)]
    elif changed=="source":source="x=300"
    elif changed=="training_source":train="wrong"
    elif changed=="tamper":(path/"fold_01.pt").write_bytes(b"changed")
    if changed:
        with pytest.raises(ValueError):io.resolve_b_reference(path,config,env,raw,cache,folds,"x=2",source,train)
    else:
        info=io.resolve_b_reference(path,config,env,raw,cache,folds,"x=2",source,train)
        assert io.load_b_reference(info,folds[0],scalers)["training"]["Student_KD"]["best_epoch"]==1
        with pytest.raises(ValueError,match="scalers"):io.load_b_reference(info,folds[0],dict(dense_sd=np.zeros(2)))


def test_missing_reference_fails_without_training(tmp_path):
    with pytest.raises(FileNotFoundError):io.resolve_b_reference(tmp_path/"missing",{},{},"d","c",[],"x=1","x=1","h")


def test_comparison_rejects_changes_outside_gain():
    io.audit_validate_comparison(dict(AMP_WEIGHT=.1,AUGMENTATION=aug.gain_protocol(0)),dict(AMP_WEIGHT=.1,AUGMENTATION=aug.gain_protocol()))
    with pytest.raises(ValueError):io.audit_validate_comparison(dict(AMP_WEIGHT=.1),dict(AMP_WEIGHT=.05))


def test_two_groups_run_in_order_and_cleanup():
    calls=[];cleanup=[]
    assert io.audit_run_groups(["B_ref","EMG_gain"],lambda x:calls.append(x) or x,lambda:cleanup.append(1))==["B_ref","EMG_gain"]
    assert len(cleanup)==2
    with pytest.raises(ValueError):io.audit_run_groups(["EMG_gain","B_ref"],lambda x:x,lambda:None)


def test_actual_network_forward_backward_finite_without_parameter_updates():
    ns=ns_notebook();batch,scalers,cols=batch_fixture();view,_=make_view(batch,scalers,cols)
    model=ns["DenseJointSemanticNet"](9,6,3,4,8,3,6,True,0)
    model.eval();before=io.cpu_state(model)
    out=model(view,"common9","emg6")
    terms=physics.physical_terms(out,batch,scalers,50)
    loss=out["pred_trial_z"].square().mean()+out["pred_dense"].square().mean()+terms["amp"]
    assert torch.isfinite(loss);loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert io.states_equal(before,model.state_dict())


def test_training_view_wiring_with_synthetic_backward_and_noop_optimizer(tmp_path,monkeypatch):
    """Execute one synthetic batch through the real loop; optimizer is replaced, weights cannot update."""
    import time
    ns=ns_notebook();batch,scalers,cols=batch_fixture()
    batch["phase_lbl"][~batch["valid"]]=-100
    ids=np.array(["a","b","c"]);spec=dict(fit_trial_ids=["a","b"],validation_trial_ids=["c"],validation_subjects=["ST01"])
    def build_batch(indices,*args):
        return {k:v[indices].clone() if torch.is_tensor(v) else v[indices].copy() for k,v in batch.items()}
    student=ns["DenseJointSemanticNet"](9,6,3,4,8,3,6,True,0)
    teacher=ns["DenseJointSemanticNet"](15,6,3,4,8,3,6,True,0);teacher.eval();teacher.requires_grad_(False)
    projector=nn.Linear(8,8)
    initial=[io.cpu_state(m) for m in (student,teacher,projector)];seen=[];teacher_seen=[]
    original=student.forward;teacher_original=teacher.forward
    def trace(b,*a,**kw):
        seen.append((b["emg6"].clone(),kw.get("masks")));return original(b,*a,**kw)
    def trace_teacher(b,*a,**kw):teacher_seen.append(b["emg6"].clone());return teacher_original(b,*a,**kw)
    monkeypatch.setattr(student,"forward",trace);monkeypatch.setattr(teacher,"forward",trace_teacher)
    steps=[]
    class NoUpdateOptimizer:
        def __init__(self,params,lr,**kwargs):self.params=list(params);self.param_groups=[dict(lr=lr)]
        def zero_grad(self,**kwargs):
            for p in self.params:p.grad=None
        def step(self):steps.append("synthetic_no_update")
    class NoUpdateScheduler:
        def __init__(self,*a,**k):pass
        def step(self):pass
    monkeypatch.setattr(torch.optim,"AdamW",NoUpdateOptimizer)
    monkeypatch.setattr(torch.optim.lr_scheduler,"CosineAnnealingLR",NoUpdateScheduler)
    ns.update(time=time,build_batch=build_batch,UIDS=ids,SUBJECTS=np.array(["HS01","HS01","ST01"]),
        TASKS=np.array(["BA","HM","HH"]),GROUPS=np.array(["healthy","healthy","affected"]),SIDES=np.array(["RX"]*3),
        ACTIVE_PHYS_COLS=cols,RUN_ID="r01",GAIN_PROBABILITY=.5,GAIN_LOW=.9,GAIN_HIGH=1.1,STUDENT_SEED=3201,
        OUT_DIR=tmp_path,LR=.0015,WEIGHT_DECAY=.02,BATCH_SIZE=16,W_DENSE_CURVE=1.,W_PHASE_SEG=.6,
        W_TRIAL_NONLIN=1.,W_RECON=.15,KD_FEAT_WEIGHT=.25,KD_DENSE_WEIGHT=.25,KD_TRIAL_WEIGHT=.15,
        AMP_WEIGHT=.1,CONS_WEIGHT=0.,PHYS_WARMUP_EPOCHS=5,PHYS_RAMP_EPOCHS=5,EARLY_STOP_PATIENCE=15,LOG_EVERY=1)
    old=copy.deepcopy(batch)
    ns["train_one_model"](student,np.array([0,1]),np.array([2]),scalers,"common9","emg6",1,3304,
        teacher=teacher,t_emg_key="emg6",projector=projector,tag="Student_KD",fold_number=1,augmentation_context=spec)
    assert steps==["synthetic_no_update"] and len(seen)==3 and len(teacher_seen)==1
    logs=pd.read_csv(tmp_path/"augmentation/fold_01/epoch_001.csv");order=[list(ids).index(t) for t in logs.parent_trial_id]
    assert torch.equal(seen[1][0],batch["emg6"][order]) and seen[1][1] is not None
    assert torch.equal(teacher_seen[0],batch["emg6"][order])
    assert torch.equal(seen[2][0],batch["emg6"][[2]]) and seen[2][1] is None
    for i,row in logs.iterrows():
        x=batch["emg6"][order[i]].numpy();g=np.array([row[f"gain_{c}"] for c in aug.GAIN_CHANNELS],np.float32)
        np.testing.assert_array_equal(seen[0][0][i].numpy(),np.clip(x*g,0,2.5))
    assert_same(batch,old)
    assert all(torch.equal(state[name],p.detach()) for state,m in zip(initial,(student,teacher,projector)) for name,p in m.named_parameters())
    assert io.states_equal(initial[1],teacher.state_dict())


def test_pairwise_export_has_primary_and_three_scalar_safeguards(tmp_path):
    for j,variant in enumerate(io.V34_VARIANTS):
        directory=tmp_path/variant
        config=dict(AMP_WEIGHT=.1,AUGMENTATION=aug.gain_protocol(0 if j==0 else .5))
        digest=io.audit_freeze(directory/"experiment_manifest.json",dict(config=config,protocol_sha256="p"))
        io.audit_write_json(directory/"COMPLETED.json",dict(experiment_sha256=digest))
        curves,trials=[],[]
        for i,subject in enumerate(["HS01","HS01","ST01"]):
            for model in ("Teacher","Student_Direct","Student_KD"):
                meta=dict(trial_id=f"t{i}",subject=subject,task="BA",group="healthy" if subject.startswith("HS") else "affected",fold=1,side="RX",model=model)
                error=[.2,.4,.6][i]*(.5**j) if model=="Student_KD" else .1
                for target in ("wrist_path_m","sternum_displacement_m"):
                    curves.append(dict(meta,target=target,truth=1,head_pred=1.25,curve_pred=1+error,head_error=.25,curve_error=error,
                        consistency_error=abs(error-.25),signed_curve_error=error,reference_discretization_error=0))
                for target in ("wrist_path_m","sternum_displacement_m","trunk_comp_ratio"):
                    trials.append(dict(meta,target=target,truth=1,pred=1.25))
        io.audit_write_csv(directory/"physical_predictions/fold_01.csv",curves)
        io.audit_physical_summary(directory)
        io.audit_write_csv(directory/"v3_trial_predictions.csv",trials)
        io.audit_write_csv(directory/"v3_dense_summary.csv",[dict(task="BA",model="Student_KD",td_curve_mae_m=.1,
            td_curve_r=.8,wspeed_curve_mae_m_s=.1,wspeed_curve_r=.9,phase_acc=.95,phase_macro_f1=.94)])
        io.audit_write_csv(directory/"v3_hybrid_readout_summary.csv",[dict(model="Hybrid_KD_plus_Phys",cohort_bal_acc=.8,lca_mae=.8,lca_spearman=.1)])
    primary=io.audit_compare_groups(tmp_path)
    assert len(primary)==1 and primary[0]["contrast"]=="EMG_gain_minus_B_ref"
    assert primary[0]["reference"]==pytest.approx(.45) and primary[0]["modified"]==pytest.approx(.225)
    guards=pd.read_csv(tmp_path/"comparison/scalar_safeguards.csv")
    assert set(guards.target)=={"wrist_path_m","sternum_displacement_m","trunk_comp_ratio"}
    assert (tmp_path/"TWO_VARIANTS_COMPLETED.json").exists()


def test_atomic_failure_preserves_existing_file(tmp_path):
    path=tmp_path/"file";path.write_text("original")
    def fail(temp):temp.write_text("partial");raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError):io.audit_atomic(path,fail)
    assert path.read_text()=="original" and list(tmp_path.iterdir())==[path]


def test_clean_diagnostic_is_same_metric_stratified_by_task_and_group(tmp_path):
    ns=ns_notebook();batch,scalers,cols=batch_fixture()
    model=ns["DenseJointSemanticNet"](9,6,3,4,8,3,6,True,0)
    def build_batch(idx,*args):return {k:v[idx].clone() if torch.is_tensor(v) else v[idx].copy() for k,v in batch.items()}
    spec=dict(fold=1,fit_subjects=["HS01","ST01"],validation_subjects=["ST02"])
    ns.update(SUBJECTS=np.array(["HS01","ST01","ST02"]),TASKS=np.array(["BA","HM","HH"]),
        GROUPS=np.array(["healthy","affected","nonaffected"]),build_batch=build_batch,s_emg_key="emg6",OUT_DIR=tmp_path)
    old=copy.deepcopy(batch);state=io.cpu_state(model)
    rows=ns["clean_diagnostic"](model,spec,scalers,"B_ref")
    main=[r for r in rows if r["role"]=="fit" and r["task"]=="ALL_TASKS" and r["group"]=="all"][0]
    assert main["n_subjects"]==2 and main["n_trials"]==2 and np.isfinite(main["curve_peak_td_mae_m"])
    assert any(r["task"]=="HM" and r["group"]=="affected" for r in rows)
    assert all(r["view"]=="clean_eval" for r in rows)
    assert_same(old,batch);assert io.states_equal(state,model.state_dict())
    assert (tmp_path/"diagnostics/fold_01_B_ref_clean_fit_val.csv").exists()


@pytest.mark.parametrize("gpu",["Tesla T4","NVIDIA A100-SXM4-40GB","NVIDIA GeForce RTX 4090"])
def test_different_gpu_reuses_original_B(tmp_path,gpu):
    path=tmp_path/"amplitude";config,env,folds,scalers=reference_fixture(path)
    current=dict(env,gpu=gpu)
    info=io.resolve_b_reference(path,config,current,"data","cache",folds,"x=2","x=3",hashlib.sha256(b"x=4").hexdigest())
    assert io.load_b_reference(info,folds[0],scalers)["training"]["Student_KD"]["best_epoch"]==1
    assert info["payload"]["environment"]["gpu"]=="NVIDIA L4" # Source provenance remains intact.


def test_gpu_change_is_recorded_but_not_a_frozen_resume_identity(tmp_path):
    first=dict(torch="same",device="cuda",gpu="NVIDIA L4")
    second=dict(first,gpu="Tesla T4")
    assert io.audit_hash(first)!=io.audit_hash(second)
    a=io.audit_freeze(tmp_path/"protocol.json",dict(environment=io.audit_environment_identity(first)))
    b=io.audit_freeze(tmp_path/"protocol.json",dict(environment=io.audit_environment_identity(second)))
    assert a==b
    # Both manifest-producing paths use the GPU-independent identity, not the observation.
    source=(HERE/"workflow.py").read_text()
    assert source.count("environment=identity_environment,")==2
    assert 'OUT_DIR/"environment_records"' in source
