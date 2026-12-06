"""Synthetic no-optimizer checks for physics, A reuse, group isolation and exports."""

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
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.model_selection import StratifiedKFold

import experiment_io as io
import physical_losses as physics
from build_notebook import BASE_SHA256

HERE = Path(__file__).resolve().parent


def notebook():
    return json.loads((HERE / "Colab_Multitask_Distill_v3_2.ipynb").read_text())


def training_source():
    return next("".join(c["source"]) for c in notebook()["cells"]
                if "".join(c["source"]).startswith("# === Cell 4："))


def namespace():
    ns = dict(vars(io)); ns.update(vars(physics))
    ns.update(np=np, pd=pd, nn=nn, random=random, HZ=50, DEVICE=torch.device("cpu"),
              pack_padded_sequence=pack_padded_sequence, pad_packed_sequence=pad_packed_sequence,
              StratifiedKFold=StratifiedKFold)
    for c in notebook()["cells"]:
        if c["cell_type"] == "code":
            nodes = [n for n in ast.parse("".join(c["source"])).body
                     if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                     and not n.name.startswith("audit_")]
            if nodes: exec(compile(ast.Module(body=nodes, type_ignores=[]), "<notebook-test>", "exec"), ns)
    return ns


def example():
    dense = torch.tensor([[[0.,2.],[2.,4.],[4.,2.],[float("nan"),float("nan")]]], requires_grad=True)
    head = torch.tensor([[3.,-.8,0.]], requires_grad=True)
    out = dict(pred_dense=dense, pred_trial_z=head)
    batch = dict(valid=torch.tensor([[True,True,True,False]]), y_trial_raw=np.array([[.08,.6,.2]], np.float32))
    scales = dict(dense_sd=np.array([.02,.1],np.float32),
                  y_trial=(np.array([.02,1.,.1],np.float32), np.array([.02,.5,.1],np.float32)))
    return out,batch,scales


@pytest.mark.parametrize("epoch,expected", [(1,0),(5,0),(6,.2),(9,.8),(10,1),(65,1)])
def test_ramp(epoch, expected):
    assert physics.physics_ramp(epoch) == pytest.approx(expected)


def test_integral_units_peak_and_invalid_padding():
    out,batch,scale=example()
    values=physics.curve_readouts(out["pred_dense"],batch["valid"],scale["dense_sd"],hz=1)
    torch.testing.assert_close(values,torch.tensor([[.6,.08]]))
    terms=physics.physical_terms(out,batch,scale,hz=1)
    assert float(terms["amp"].detach()) == pytest.approx(0,abs=1e-10)
    assert float(terms["cons"].detach()) == pytest.approx(0,abs=1e-10)


def test_target_scales_and_ratio_exclusion():
    out,batch,scale=example()
    batch["y_trial_raw"][0,:2]=[.04,.9]
    first=physics.physical_terms(out,batch,scale,hz=1)
    assert float(first["amp"].detach()) == pytest.approx(.84,abs=1e-6)
    batch["y_trial_raw"][0,2]=1e6
    out["pred_trial_z"] = torch.tensor([[3.,-.8,1e6]],requires_grad=True)
    second=physics.physical_terms(out,batch,scale,hz=1)
    torch.testing.assert_close(first["amp"],second["amp"])
    torch.testing.assert_close(first["cons"],second["cons"])


def test_consistency_detaches_head_and_keeps_curve_gradient():
    out,batch,scale=example()
    out["pred_trial_z"]=torch.zeros((1,3),requires_grad=True)
    terms=physics.physical_terms(out,batch,scale,hz=1)
    curve_grad,head_grad=torch.autograd.grad(terms["cons"],(out["pred_dense"],out["pred_trial_z"]),allow_unused=True)
    assert head_grad is None
    assert torch.isfinite(curve_grad).all() and curve_grad.abs().sum()>0
    assert torch.equal(curve_grad[:,3:],torch.zeros_like(curve_grad[:,3:]))


@pytest.mark.parametrize("enabled,weights", [(True,(0.,0.)),(False,(.1,.05))])
def test_baseline_and_reference_objectives_exactly_unchanged(enabled,weights):
    value=torch.tensor(2.,requires_grad=True)
    original=value.square()
    result,a,c=physics.add_physical_loss(original,None,20,*weights,enabled)
    assert result is original and a==c==0
    result.backward()
    assert float(value.grad)==4


def test_warmup_does_not_backpropagate_new_terms():
    value=torch.tensor(2.,requires_grad=True)
    original=value.square()
    result,a,c=physics.add_physical_loss(original,{"amp":value**3,"cons":value**4},5,.1,.05,True)
    assert result is original and a==c==0


@pytest.mark.parametrize("badmask", [[[True,False,True,False]], [[True,False,False,False]]])
def test_invalid_frame_layout_rejected(badmask):
    out,_,scale=example()
    with pytest.raises(ValueError):
        physics.curve_readouts(out["pred_dense"],torch.tensor(badmask),scale["dense_sd"])


def test_standalone_sources_and_zero_executions():
    base=HERE.parent/"v3/Colab_Multitask_Distill_v3_1.ipynb"
    assert hashlib.sha256(base.read_bytes()).hexdigest()==BASE_SHA256
    sources=["".join(c["source"]) for c in notebook()["cells"]]
    assert (HERE/"experiment_io.py").read_text() in sources
    assert (HERE/"physical_losses.py").read_text() in sources
    for c in notebook()["cells"]:
        if c["cell_type"]=="code":
            ast.parse("".join(c["source"]))
            assert c["outputs"]==[] and c["execution_count"] is None
    assert 'REFERENCE_MODE = "reuse_v3_1"' in sources[1]
    assert 'REUSE_BASELINE_A = True' in sources[1]


def test_split_seed_is_independent_of_student_seed():
    ns=namespace()
    subjects=np.array([f"{g}{i:02d}" for g in ("HS","ST") for i in range(1,11) for _ in range(2)])
    ns.update(SUBJECTS=subjects,UIDS=np.array([f"{s}_{i%2}" for i,s in enumerate(subjects)]),
              SPLIT_SEED=3201,STUDENT_SEED=3201,N_FOLDS=5)
    first=ns["make_fold_plan"]()
    ns["STUDENT_SEED"]=3202
    assert ns["make_fold_plan"]()==first
    assert len({s for row in first for s in row["test_subjects"]})==20


def test_same_initial_models_per_arm_and_student_only_seed_change():
    ns=namespace()
    ns.update(t_emg_ch=6,t_use_emg=True,SELECTED_TASKS=["BA","HM","HH"],
              NONLIN_TARGETS=["td","path","ratio"],phys_dim=2,USE_EMG_IN_STUDENT=True,DROPOUT=.25)
    a=ns["make_models"](3302,3302)
    b=ns["make_models"](3302,3302)
    c=ns["make_models"](3302,3303)
    for x,y in zip(a,b):
        assert all(torch.equal(v,y.state_dict()[k]) for k,v in x.state_dict().items())
    for i in (0,1):
        assert all(torch.equal(v,c[i].state_dict()[k]) for k,v in a[i].state_dict().items())
    assert any(not torch.equal(v,c[2].state_dict()[k]) for k,v in a[2].state_dict().items())


def test_actual_network_consistency_gradient_does_not_directly_update_trial_head():
    ns=namespace()
    model=ns["DenseJointSemanticNet"](9,6,3,4,8,3,2,True,0)
    model.eval()
    batch=dict(common9=torch.randn(2,9,9),emg6=torch.rand(2,9,6),
        task_id=torch.tensor([0,1]),lengths=torch.tensor([9,7]),
        valid=torch.arange(9)[None,:]<torch.tensor([9,7])[:,None],phys=torch.ones(2,2),
        y_trial_raw=np.ones((2,3),np.float32))
    out=model(batch,"common9","emg6")
    scales=dict(dense_sd=np.array([.1,.5],np.float32),y_trial=(np.zeros(3,np.float32),np.ones(3,np.float32)))
    physics.physical_terms(out,batch,scales)["cons"].backward()
    assert all(p.grad is None for p in model.trial_head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.dense_head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.frame_fuse.parameters())


def reference_fixture(tmp_path):
    directory=tmp_path/"old_baseline"; directory.mkdir()
    folds=[dict(fold=1,fit_subjects=["HS01"],validation_subjects=["HS02"],test_subjects=["ST01"])]
    config=dict(SEED=3201,N_FOLDS=5,LR=.0015,teacher_initialization="seed+101*fold before constructor")
    payload=dict(arm="baseline",config=config,data_sha256="data",cache_sha256="cache",
        protocol_sha256="protocol",logic_sha256="logic",executed_cells_sha256="cells",environment={"torch":"same"})
    manifest=dict(schema="bme3201-v3.1-audit-1",sha256=io.audit_hash(payload),payload=payload)
    io.audit_write_json(directory/"experiment_manifest.json",manifest)
    io.audit_write_json(directory/"fold_splits.json",folds)
    sources=dict(cells={"Cell 2":"x = 2\n","Cell 3":"x = 3\n","Cell 4":"x = 4"})
    io.audit_write_json(directory/"executed_sources.json",sources)
    scales=dict(dense_sd=np.array([.1,.5],np.float32))
    stats=dict(best_epoch=1,epochs_ran=1,history=[{"epoch":1,"val_loss":.1}],best_val=.1)
    identity=dict(experiment_sha256=manifest["sha256"],protocol_sha256="protocol",fold_sha256=io.audit_hash(folds[0]),
        fold=1,data_sha256="data",cache_sha256="cache",executed_logic_sha256="logic",executed_cells_sha256="cells")
    saved=dict(schema="bme3201-v3.1-audit-1",identity=identity,scalers=scales,
        training={k:copy.deepcopy(stats) for k in ("Teacher","Student_Direct","Student_KD")})
    for key in ("teacher","student_direct","student_kd","projector"):
        module=nn.Linear(2,1)
        with torch.no_grad():
            for p in module.parameters():p.fill_(3)
        saved[key]=module.state_dict()
    path=directory/"fold_01.pt";torch.save(saved,path)
    io.audit_write_json(directory/"artifact_manifest.json",[dict(file=path.name,sha256=io.audit_file_hash(path),bytes=path.stat().st_size)])
    io.audit_write_json(directory/"COMPLETED.json",dict(experiment_sha256=manifest["sha256"],
        artifact_manifest_sha256=io.audit_file_hash(directory/"artifact_manifest.json")))
    return directory,folds,config,scales,saved


def test_reference_validation_and_full_A_import_without_training(tmp_path):
    directory,folds,config,scales,old=reference_fixture(tmp_path)
    info=io.audit_resolve_reference("reuse_v3_1",directory,"data","cache",folds,config,"x = 3\n","x = 2\n")
    new_config=dict(config,STUDENT_SEED=3201)
    assert io.audit_baseline_reuse_status(info,new_config,{"torch":"same"})["reuse"]
    source=ast.parse(training_source())
    branch=next(n for n in ast.walk(source) if isinstance(n,ast.If) and "A_REUSE_STATUS" in ast.unparse(n.test))
    models=[nn.Linear(2,1) for _ in range(4)]
    checkpoint_path=tmp_path/"new_A/fold_01.pt"
    ns=dict(vars(io))
    ns.update(resumed=False,EXPERIMENT_ARM="baseline",A_REUSE_STATUS={"reuse":True},REFERENCE_INFO=info,
        fold_spec=folds[0],scalers=scales,checkpoint_identity={"new":"identity"},ckpt_path=checkpoint_path,
        teacher=models[0],student_direct=models[1],student_kd=models[2],projector=models[3],fold=1)
    # This executes the real import branch, with no train_one_model in the namespace.
    exec(compile(ast.Module(body=[branch],type_ignores=[]),"<import-A-test>","exec"),ns)
    assert ns["resumed"] is True
    for key,model in zip(("teacher","student_direct","student_kd","projector"),models):
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in old[key].items())
    restored=io.audit_load_checkpoint(checkpoint_path,{"new":"identity"},scales)
    assert restored["training"]["Student_KD"]["best_epoch"]==1


@pytest.mark.parametrize("change", ["student_seed","environment","LR"])
def test_A_reuse_rejected_when_training_conditions_change(tmp_path,change):
    directory,folds,config,_,_=reference_fixture(tmp_path)
    info=io.audit_resolve_reference("reuse_v3_1",directory,"data","cache",folds,config,"x=3","x=2")
    new=dict(config,STUDENT_SEED=3201);env={"torch":"same"}
    if change=="student_seed":new["STUDENT_SEED"]=3202
    elif change=="environment":env["torch"]="different"
    else:new["LR"]*=2
    assert not io.audit_baseline_reuse_status(info,new,env)["reuse"]


def test_missing_reference_is_not_silently_retrained_by_default(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.audit_resolve_reference("reuse_v3_1",tmp_path/"absent","d","c",[],{},"x=1","x=1")


def test_reference_source_check_tolerates_ipython_trailing_newline_only(tmp_path):
    directory,folds,config,_,_=reference_fixture(tmp_path)
    digest=hashlib.sha256("x = 4\n".rstrip().encode()).hexdigest()
    info=io.audit_resolve_reference("reuse_v3_1",directory,"data","cache",folds,config,"x=3","x=2",digest)
    assert info["mode"]=="reuse_v3_1"
    with pytest.raises(ValueError,match="training code"):
        io.audit_resolve_reference("reuse_v3_1",directory,"data","cache",folds,config,"x=3","x=2","wrong")


def test_three_arm_queue_order_cleanup_and_failure():
    events=[]
    assert io.audit_run_groups(io.V32_ARMS,lambda a:events.append(a) or a,lambda:events.append("cleanup"))==list(io.V32_ARMS)
    assert events==["baseline","cleanup","amplitude","cleanup","amplitude_consistency","cleanup"]
    events=[]
    def broken(a):
        events.append(a)
        if a=="amplitude":raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError):io.audit_run_groups(io.V32_ARMS,broken,lambda:events.append("cleanup"))
    assert events==["baseline","cleanup","amplitude","cleanup"]


def test_complete_logic_fingerprint_and_early_stop_preserved():
    tree=ast.parse(training_source())
    names=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=="LOGIC_NAMES" for t in n.targets))
    assert len(io.audit_code_hash(namespace(),names))==64
    func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="train_one_model")
    monitor=next(n for n in ast.walk(func) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=="val_loss" for t in n.targets))
    assert "v_phys" not in ast.unparse(monitor.value)
    assert all(x in ast.unparse(monitor.value) for x in ("W_DENSE_CURVE","W_PHASE_SEG","W_TRIAL_NONLIN"))


def test_no_random_draws_in_new_physical_computation():
    out,batch,scale=example()
    before=torch.get_rng_state().clone()
    terms=physics.physical_terms(out,batch,scale,hz=1)
    original=out["pred_trial_z"].square().mean()
    physics.add_physical_loss(original,terms,10,.1,.05,True)
    assert torch.equal(before,torch.get_rng_state())


def test_numpy_export_matches_torch_physical_readouts():
    out,batch,scale=example()
    raw=(out["pred_dense"].detach()*torch.tensor(scale["dense_sd"])).numpy()
    head=(out["pred_trial_z"].detach()*torch.tensor(scale["y_trial"][1])+torch.tensor(scale["y_trial"][0])).numpy()
    rows=io.audit_curve_rows([dict(trial_id="a")],[3],raw,raw,head,batch["y_trial_raw"],hz=1)
    values=physics.curve_readouts(out["pred_dense"],batch["valid"],scale["dense_sd"],hz=1).detach().numpy()[0]
    for row,value in zip(rows,values):
        assert row["curve_pred"]==pytest.approx(value)
        assert row["curve_error"]==pytest.approx(0,abs=1e-7)


@pytest.mark.parametrize("mismatch", ["data", "cache", "folds", "model"])
def test_reference_rejects_incompatible_existing_files(tmp_path,mismatch):
    directory,folds,config,_,_=reference_fixture(tmp_path)
    raw,cache,model="data","cache","x=3"
    if mismatch=="data":raw="different"
    elif mismatch=="cache":cache="different"
    elif mismatch=="folds":folds=[dict(folds[0],test_subjects=["HS03"])]
    else:model="x=999"
    with pytest.raises(ValueError):
        io.audit_resolve_reference("auto",directory,raw,cache,folds,config,model,"x=2")


def test_three_group_reports_use_participant_means_and_preserve_original_three_targets(tmp_path):
    settings=io.audit_arm_settings()
    for j,arm in enumerate(io.V32_ARMS):
        directory=tmp_path/arm
        config=dict(KD_TRIAL_WEIGHT=.15,**settings[arm])
        digest=io.audit_freeze(directory/"experiment_manifest.json",dict(config=config,protocol_sha256="same"))
        io.audit_write_json(directory/"COMPLETED.json",dict(experiment_sha256=digest))
        curves,trials=[],[]
        for i,subject in enumerate(["HS01","HS01","ST01"]):
            for model in ("Teacher","Student_Direct","Student_KD"):
                meta=dict(trial_id=f"t{i}",subject=subject,task="BA",group="healthy" if subject.startswith("HS") else "affected",fold=1,side="RX",model=model)
                error=([.2,.4,.6][i]*(.5**j)) if model=="Student_KD" else .1
                for target in ("wrist_path_m","sternum_displacement_m"):
                    curves.append(dict(meta,target=target,truth=1,head_pred=1.25,curve_pred=1+error,
                        head_error=.25,curve_error=error,consistency_error=abs(error-.25),
                        signed_curve_error=error,reference_discretization_error=0))
                for target in ("wrist_path_m","sternum_displacement_m","trunk_comp_ratio"):
                    trials.append(dict(meta,target=target,truth=1,pred=1.25))
        io.audit_write_csv(directory/"physical_predictions/fold_01.csv",curves)
        io.audit_physical_summary(directory)
        io.audit_write_csv(directory/"v3_trial_predictions.csv",trials)
        io.audit_write_csv(directory/"v3_dense_summary.csv",[dict(task="BA",model="Student_KD",
            td_curve_mae_m=.1,td_curve_r=.8,wspeed_curve_mae_m_s=.1,wspeed_curve_r=.9,phase_acc=.95,phase_macro_f1=.94)])
        io.audit_write_csv(directory/"v3_hybrid_readout_summary.csv",[dict(model="Hybrid_KD_plus_Phys",cohort_bal_acc=.75,lca_mae=.8,lca_spearman=.1)])
    primary=io.audit_compare_groups(tmp_path)
    ba=next(x for x in primary if x["contrast"]=="B_minus_A")
    assert ba["reference"]==pytest.approx(.45)
    assert ba["modified"]==pytest.approx(.225)
    assert ba["n_subjects"]==2
    guards=pd.read_csv(tmp_path/"comparison/scalar_safeguards.csv")
    assert set(guards.target)=={"wrist_path_m","sternum_displacement_m","trunk_comp_ratio"}
    assert (tmp_path/"THREE_GROUPS_COMPLETED.json").exists()
