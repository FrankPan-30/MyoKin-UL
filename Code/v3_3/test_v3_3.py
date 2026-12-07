"""Synthetic validation and resume tests. No optimizer steps or research fitting."""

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

import experiment_io as io
import physical_losses as physics
from selection import GuardedSelector,validation_metrics
from build_notebook import BASE_SHA256

HERE=Path(__file__).resolve().parent


def metrics(curve=.2,scalars=(.1,.2,.03),phase=.9):
    return dict(subjects=["HS01","ST01"],n_trials=3,scalar_mae=list(scalars),curve_path_mae=curve,phase_f1=phase)


def ns_notebook():
    ns=dict(vars(io));ns.update(vars(physics))
    ns.update(np=np,pd=pd,nn=nn,random=random,HZ=50,DEVICE=torch.device("cpu"),
        GuardedSelector=GuardedSelector,validation_metrics=validation_metrics,
        pack_padded_sequence=pack_padded_sequence,pad_packed_sequence=pad_packed_sequence,
        StratifiedKFold=StratifiedKFold)
    nb=json.loads((HERE/"Colab_Multitask_Distill_v3_3.ipynb").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"]=="code":
            nodes=[n for n in ast.parse("".join(cell["source"])).body
                   if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
            if nodes:exec(compile(ast.Module(body=nodes,type_ignores=[]),"<v33-test>","exec"),ns)
    return ns


@pytest.mark.parametrize("index",[0,1,2])
def test_each_scalar_guard_is_independent(index):
    selector=GuardedSelector(metrics(),48)
    candidate=metrics(curve=.1)
    candidate["scalar_mae"][index]+=1e-4
    assert not selector.consider(1,candidate)
    assert selector.summary()["fallback_to_reference"]


def test_phase_guard_and_exact_equality():
    selector=GuardedSelector(metrics(),48)
    assert not selector.consider(1,metrics(curve=.1,phase=.899))
    assert selector.consider(2,metrics(curve=.1))
    assert selector.summary()["selected_epoch"]==2


def test_reference_competes_and_ties_keep_existing_checkpoint():
    selector=GuardedSelector(metrics(),48)
    assert not selector.consider(1,metrics(curve=.3,scalars=(.05,.1,.02)))
    assert not selector.consider(2,metrics(curve=.2))
    assert selector.summary()["selected_source"]=="B_ref"
    assert selector.consider(3,metrics(curve=.15))
    assert not selector.consider(4,metrics(curve=.15))
    assert selector.consider(5,metrics(curve=.12))
    assert selector.summary()["selected_epoch"]==5


def test_wrong_validation_population_rejected():
    selector=GuardedSelector(metrics(),48)
    different=metrics(curve=.1);different["subjects"]=["HS02","ST02"]
    with pytest.raises(ValueError,match="different validation"):
        selector.consider(1,different)


@pytest.mark.parametrize("field,value",[("curve_path_mae",float("nan")),("phase_f1",1.1),("scalar_mae",[.1,.2])])
def test_invalid_metrics_rejected(field,value):
    data=metrics();data[field]=value
    with pytest.raises(ValueError):GuardedSelector(data,48)


def test_metrics_are_participant_macro_and_mask_padding():
    # HS has two trials, ST one; participant weighting differs from frame/trial pooling.
    truth=np.zeros((3,3),np.float32)
    out=dict(pred_trial_z=torch.tensor([[1.,1.,1.],[3.,3.,3.],[6.,6.,6.]]),
        phase_logits=torch.tensor([[[4.,0.,0.],[0.,4.,0.],[0.,0.,4.],[float("nan"),0.,0.]]]*3))
    batch=dict(y_trial_raw=truth,valid=torch.tensor([[True,True,True,False]]*3),
               phase_lbl=torch.tensor([[0,1,2,-100]]*3))
    scalers=dict(y_trial=(np.zeros(3),np.ones(3)))
    value=validation_metrics(out,batch,scalers,["HS01","HS01","ST01"],["HS01","ST01"],torch.tensor([[1.,0.],[3.,0.],[6.,0.]]))
    assert value["scalar_mae"]==[4.,4.,4.]
    assert value["curve_path_mae"]==4 and value["phase_f1"]==1
    with pytest.raises(ValueError,match="internal-validation"):
        validation_metrics(out,batch,scalers,["HS01","HS01","ST01"],["HS02","ST02"],torch.ones(3,2))


def snapshot(value,epoch=1):
    stats=dict(best_epoch=epoch,epochs_ran=max(epoch,2),best_val=.1,history=[dict(epoch=i,val_loss=.1) for i in range(1,max(epoch,2)+1)])
    return dict(student_kd=nn.Linear(2,1).state_dict(),projector=nn.Linear(2,1).state_dict(),training=stats)


def bundle_result():
    selector=GuardedSelector(metrics(),1)
    selector.consider(1,metrics(curve=.1))
    selector.consider(2,metrics(curve=.15))
    return dict(B_low=snapshot(1),B_guarded=snapshot(2),selection=selector.summary(),candidate_records=selector.records)


def test_single_fit_dual_restore_and_missing_guarded_bundle(tmp_path):
    calls=[]
    def factory():calls.append(1);return bundle_result()
    path=tmp_path/"dual.pt";scales=dict(dense_sd=np.ones(2))
    bundle,created=io.load_or_train_dual(path,{"id":1},scales,factory)
    assert created and calls==[1]
    _,created=io.load_or_train_dual(path,{"id":1},scales,factory)
    assert not created and calls==[1]
    io.load_dual_bundle(path,{"id":1},scales)
    assert calls==[1]
    with pytest.raises(ValueError,match="incompatible"):
        io.load_or_train_dual(path,{"id":2},scales,factory)
    assert calls==[1]


def test_bundle_guards_and_scalers_validated(tmp_path):
    path=tmp_path/"dual.pt";scales=dict(dense_sd=np.ones(2))
    io.load_or_train_dual(path,{"id":1},scales,bundle_result)
    with pytest.raises(ValueError,match="scalers"):
        io.load_dual_bundle(path,{"id":1},dict(dense_sd=np.zeros(2)))
    b=torch.load(path,weights_only=False);b["selection"]["selected"]["scalar_mae"][2]=10
    torch.save(b,path)
    with pytest.raises(ValueError,match="protections"):
        io.load_dual_bundle(path,{"id":1},scales)


def test_atomic_failure_keeps_prior_weights(tmp_path):
    path=tmp_path/"weights.pt";path.write_bytes(b"original")
    def fail(temp):temp.write_bytes(b"partial");raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError):io.audit_atomic(path,fail)
    assert path.read_bytes()==b"original" and list(tmp_path.iterdir())==[path]


def test_truncated_candidate_history_cannot_resume(tmp_path):
    path=tmp_path/"dual.pt";scales=dict(dense_sd=np.ones(2))
    io.load_or_train_dual(path,{"id":1},scales,bundle_result)
    b=torch.load(path,weights_only=False);b["candidate_records"].pop()
    torch.save(b,path)
    with pytest.raises(ValueError,match="candidate history"):
        io.load_dual_bundle(path,{"id":1},scales)


def test_standalone_sources_and_old_notebook_unchanged():
    old=HERE.parent/"v3_2/Colab_Multitask_Distill_v3_2.ipynb"
    assert hashlib.sha256(old.read_bytes()).hexdigest()==BASE_SHA256
    nb=json.loads((HERE/"Colab_Multitask_Distill_v3_3.ipynb").read_text())
    sources=["".join(c["source"]) for c in nb["cells"]]
    for name in ("selection.py","experiment_io.py","physical_losses.py"):
        assert (HERE/name).read_text() in sources
    for c in nb["cells"]:
        if c["cell_type"]=="code":
            ast.parse("".join(c["source"]))
            assert c["outputs"]==[] and c["execution_count"] is None
    train=next(s for s in sources if s.startswith("# === Cell 4："))
    assert train.count("trained=train_one_model(")==1
    assert 'LOW_AMP_WEIGHT = 0.05' in sources[1]
    assert 'REFERENCE_MODE' not in sources[1]


def test_trainer_early_stop_is_original_and_selector_uses_only_validation():
    ns=ns_notebook()
    nb=json.loads((HERE/"Colab_Multitask_Distill_v3_3.ipynb").read_text())
    train=next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("# === Cell 4："))
    tree=ast.parse(train)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="train_one_model")
    monitor=next(n for n in ast.walk(fn) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="val_loss" for t in n.targets))
    expression=ast.unparse(monitor.value)
    assert "v_phys" not in expression and all(k in expression for k in ("v_dns","v_ph","v_tr"))
    assert "te_idx" not in ast.unparse(fn)
    names=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="LOGIC_NAMES" for t in n.targets))
    assert len(io.audit_code_hash(ns,names))==64


def test_actual_workflow_ref_and_guarded_paths_never_train(tmp_path):
    ns=ns_notebook()
    spec=dict(fold=1,fit_subjects=["HS01"],validation_subjects=["HS02","ST01"],test_subjects=["ST02"])
    reference={key:nn.Linear(2,1).state_dict() for key in ("teacher","student_direct","student_kd","projector")}
    reference["training"]={k:snapshot(1)["training"] for k in ("Teacher","Student_Direct","Student_KD")}
    ns.update(load_b_reference=lambda *a:reference,make_models=lambda *a:tuple(nn.Linear(2,1) for _ in range(4)),
        REFERENCE_INFO=dict(checkpoint_sha256={"fold_01.pt":"ref"}),REFERENCE_SEED=3201,STUDENT_SEED=3201,
        BATCH_DIR=tmp_path,OUT_DIR=tmp_path/"B_guarded",RAW_DATA_HASH="data",CACHE_HASH="cache",LOW_AMP_WEIGHT=.05,
        v33_legacy_config=lambda:{"LR":.0015})
    def no_training(*args,**kwargs):raise AssertionError("Unexpected training call")
    ns["train_one_model"]=no_training
    scales=dict(dense_sd=np.ones(2))
    result=ns["v33_load_fold"]("B_ref",spec,scales,"p","l","c")
    assert result[-1] is False and io.states_equal(result[2].state_dict(),reference["student_kd"])
    with pytest.raises(FileNotFoundError,match="Run B_low"):
        ns["v33_load_fold"]("B_guarded",spec,scales,"p","l","c")
    identity=dict(protocol_sha256="p",fold_sha256=io.audit_hash(spec),reference_checkpoint_sha256="ref",
        logic_sha256="l",cells_sha256="c",data_sha256="data",cache_sha256="cache",
        training_config_sha256=io.audit_hash(dict(LR=.0015,AMP_WEIGHT=.05)))
    path=tmp_path/"training_bundles/fold_01.pt"
    io.load_or_train_dual(path,identity,scales,bundle_result)
    guarded=ns["v33_load_fold"]("B_guarded",spec,scales,"p","l","c")
    assert not guarded[-1] and guarded[-2]==io.audit_file_hash(path)
    low=ns["v33_load_fold"]("B_low",spec,scales,"p","l","c")
    assert low[5]["selected_source"]=="B_low" and not low[-1]


def test_fallback_snapshot_assembly_uses_reference_states_not_low_best():
    ns=ns_notebook()
    nb=json.loads((HERE/"Colab_Multitask_Distill_v3_3.ipynb").read_text())
    source=next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("# === Cell 4："))
    fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="train_one_model")
    start=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Import) and any(a.name=="copy" for a in n.names))
    body=fn.body[start:]
    assemble=ast.FunctionDef(name="assemble",args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),
                             body=body,decorator_list=[],returns=None,type_comment=None,type_params=[])
    selector=GuardedSelector(metrics(),1);selector.consider(1,metrics(curve=.3))
    model=nn.Linear(2,1);model.audit_training=snapshot(1)["training"]
    ref=snapshot(9)
    ns.update(model=model,selector=selector,selection_context=dict(reference_training=ref["training"]),
              guarded_student=ref["student_kd"],guarded_projector=ref["projector"],history=model.audit_training["history"])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[assemble],type_ignores=[])),"<fallback-test>","exec"),ns)
    out=ns["assemble"]()
    assert out.guarded_selection["fallback_to_reference"]
    assert io.states_equal(out.guarded_snapshot["student_kd"],ref["student_kd"])


def test_guarded_snapshot_uses_candidate_epoch_and_matching_projector():
    ns=ns_notebook()
    nb=json.loads((HERE/"Colab_Multitask_Distill_v3_3.ipynb").read_text())
    source=next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("# === Cell 4："))
    fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="train_one_model")
    start=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Import) and any(a.name=="copy" for a in n.names))
    assembly=ast.FunctionDef(name="assemble",args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=fn.body[start:],decorator_list=[],returns=None,type_comment=None,type_params=[])
    selector=GuardedSelector(metrics(),1)
    assert selector.consider(2,metrics(curve=.1))
    model=nn.Linear(2,1);model.audit_training=snapshot(1)["training"]
    model.audit_training["history"][1]["val_loss"]=.05
    selected=snapshot(2)
    ns.update(model=model,selector=selector,selection_context={},guarded_student=selected["student_kd"],
              guarded_projector=selected["projector"],history=model.audit_training["history"])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[assembly],type_ignores=[])),"<selected-epoch-test>","exec"),ns)
    out=ns["assemble"]()
    assert out.guarded_snapshot["training"]["best_epoch"]==2
    assert out.guarded_snapshot["training"]["best_val"]==.05
    assert model.audit_training["best_epoch"]==1
    assert io.states_equal(out.guarded_snapshot["projector"],selected["projector"])


def reference_fixture(path):
    path.mkdir()
    config=dict(LR=.0015,AMP_WEIGHT=.1,CONS_WEIGHT=0)
    env=dict(torch="same",gpu="NVIDIA L4")
    folds=[dict(fold=1,validation_subjects=["HS01","ST01"])]
    payload=dict(arm="amplitude",config=config,environment=env,data_sha256="data",cache_sha256="cache",
                 protocol_sha256="p",logic_sha256="l",executed_cells_sha256="c")
    manifest=dict(schema="bme3201-v3.2-audit-1",payload=payload,sha256=io.audit_hash(payload))
    io.audit_write_json(path/"experiment_manifest.json",manifest)
    io.audit_write_json(path/"fold_splits.json",folds)
    io.audit_write_json(path/"executed_sources.json",dict(cells={"Cell 2":"x=2","Cell 3":"x=3","Cell 4":"x=4"}))
    scales=dict(dense_sd=np.ones(2))
    data=dict(schema="bme3201-v3.2-audit-1",identity=dict(experiment_sha256=manifest["sha256"],protocol_sha256="p",
        fold_sha256=io.audit_hash(folds[0]),fold=1,data_sha256="data",cache_sha256="cache",executed_logic_sha256="l",executed_cells_sha256="c"),
        scalers=scales,training={k:snapshot(1)["training"] for k in ("Teacher","Student_Direct","Student_KD")})
    for key in ("teacher","student_direct","student_kd","projector"):data[key]=nn.Linear(2,1).state_dict()
    file=path/"fold_01.pt";torch.save(data,file)
    io.audit_write_json(path/"artifact_manifest.json",[dict(file=file.name,bytes=file.stat().st_size,sha256=io.audit_file_hash(file))])
    io.audit_write_json(path/"COMPLETED.json",dict(experiment_sha256=manifest["sha256"],artifact_manifest_sha256=io.audit_file_hash(path/"artifact_manifest.json")))
    return config,env,folds,scales


def test_verified_existing_B_loads_without_fitting(tmp_path):
    directory=tmp_path/"amplitude"
    config,env,folds,scales=reference_fixture(directory)
    info=io.resolve_b_reference(directory,config,env,"data","cache",folds,"x=2","x=3",hashlib.sha256(b"x=4").hexdigest())
    loaded=io.load_b_reference(info,folds[0],scales)
    assert loaded["training"]["Student_KD"]["best_epoch"]==1
    with pytest.raises(ValueError,match="scalers"):
        io.load_b_reference(info,folds[0],dict(dense_sd=np.zeros(2)))


@pytest.mark.parametrize("changed",["config","environment","data","cache","folds","source"])
def test_reference_incompatibility_never_starts_new_training(tmp_path,changed):
    directory=tmp_path/"amplitude"
    config,env,folds,_=reference_fixture(directory)
    data,cache,source="data","cache","x=3"
    if changed=="config":config=dict(config,LR=.003)
    elif changed=="environment":env=dict(env,gpu="Tesla T4")
    elif changed=="data":data="other"
    elif changed=="cache":cache="other"
    elif changed=="folds":folds=[dict(fold=2,validation_subjects=["HS01","ST01"])]
    else:source="x=999"
    with pytest.raises(ValueError):
        io.resolve_b_reference(directory,config,env,data,cache,folds,"x=2",source,hashlib.sha256(b"x=4").hexdigest())


def test_reference_missing_fails_instead_of_retraining(tmp_path):
    with pytest.raises(FileNotFoundError):io.resolve_b_reference(tmp_path/"missing",{},{},"d","c",[],"x=1","x=1","h")


def test_variant_comparison_exports_all_three_safeguards(tmp_path):
    for j,variant in enumerate(io.V33_VARIANTS):
        directory=tmp_path/variant
        cfg=dict(AMP_WEIGHT=.1 if j==0 else .05,CONS_WEIGHT=0,
                 SELECTION_RULE="guarded" if j==2 else "original")
        digest=io.audit_freeze(directory/"experiment_manifest.json",dict(config=cfg,protocol_sha256="p"))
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
    assert {r["contrast"] for r in primary}=={"B_low_minus_B_ref","B_guarded_minus_B_low"}
    assert primary[0]["reference"]==pytest.approx(.45) and primary[0]["modified"]==pytest.approx(.225)
    table=pd.read_csv(tmp_path/"comparison/scalar_safeguards.csv")
    assert set(table.target)=={"wrist_path_m","sternum_displacement_m","trunk_comp_ratio"}
    assert (tmp_path/"THREE_VARIANTS_COMPLETED.json").exists()


def test_actual_network_validation_forward_is_finite_without_optimization():
    ns=ns_notebook()
    model=ns["DenseJointSemanticNet"](9,6,3,4,8,3,2,True,0)
    model.eval()
    batch=dict(common9=torch.randn(2,9,9),emg6=torch.rand(2,9,6),task_id=torch.tensor([0,1]),
        lengths=torch.tensor([9,7]),valid=torch.arange(9)[None,:]<torch.tensor([9,7])[:,None],
        phys=torch.ones(2,2),y_trial_raw=np.ones((2,3),np.float32),phase_lbl=torch.tensor([[0,0,0,1,1,1,2,2,2],[0,0,1,1,2,2,2,-100,-100]]))
    scales=dict(dense_sd=np.array([.1,.5],np.float32),y_trial=(np.zeros(3,np.float32),np.ones(3,np.float32)))
    with torch.no_grad():
        out=model(batch,"common9","emg6")
        terms=physics.physical_terms(out,batch,scales)
        value=validation_metrics(out,batch,scales,["HS01","ST01"],["HS01","ST01"],terms["curve"])
    assert np.isfinite(value["scalar_mae"]).all() and np.isfinite(value["curve_path_mae"])
