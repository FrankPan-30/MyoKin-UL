"""Local verification suite for v3.6 (V35_ref baseline vs FK_v36) before Colab GPU run.

No research training is run here. Verifies:
  1. Standalone notebook JSON/AST integrity and Cell 2/3/4/5 headers.
  2. Deterministic V3.6 common9 FK priors: 6 cont ch + 2 scalar priors, zero padding, fit-only scalers.
  3. V36StudentNet init identity (s_trial=1, delta_v=0, phase_resid=0, boundary gate ~0 deep in Outward),
     curve-coupled scalar head outputs, and finite gradients through every head.
  4. Real archived v3.5 FK_prior reference compatibility (hashes, folds, Cell 2/3 AST, fold_01.pt load
     into frozen FKPriorStudentNet).
  5. Built-in SPARC evaluator exact match against real v3.5 comparison CSV.
  6. End-to-end execution of notebook definition cells (Cells 0..8), V35_ref & FK_v36 predict_model,
     clean_diagnostic, and 1-epoch smoke run of train_v36_student (discarded in tmp_path).
"""
import ast
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "myokin_mpl_cache"))

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V35_FK = ROOT / "model_results/v3_5_BA_HM_HH_emg6_split3201_student3201_r01/FK_prior"
V35_COMP = ROOT / "model_results/v3_5_BA_HM_HH_emg6_split3201_student3201_r01/comparison"

sys.path.insert(0, str(HERE))
import fk_prior_v36 as fkv
import sparc_eval
import experiment_io as eio


def _load_seq_encoder():
    nb = json.loads((HERE / "Colab_Multitask_Distill_v3_6.ipynb").read_text(encoding="utf-8"))
    cell3 = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("# === Cell 3："))
    ns = {"nn": nn, "torch": torch, "np": np, "DEVICE": torch.device("cpu"),
          "pack_padded_sequence": nn.utils.rnn.pack_padded_sequence,
          "pad_packed_sequence": nn.utils.rnn.pad_packed_sequence}
    exec(cell3, ns)
    return ns["SeqBranchEncoder"]


def test_notebook_structure_and_ast():
    nb_path = HERE / "Colab_Multitask_Distill_v3_6.ipynb"
    assert nb_path.exists(), "Run build_notebook.py first"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 10
    for src in code_cells:
        ast.parse(src)
    for label in ("Cell 2", "Cell 3", "Cell 4", "Cell 5"):
        assert any(src.lstrip().startswith(f"# === {label}：") for src in code_cells), f"Missing {label}"


def test_v36_priors_and_fit_only_scalers():
    rng = np.random.default_rng(3201)
    N, Tmax = 6, 80
    lengths = np.array([50, 60, 70, 55, 65, 80], dtype=np.int32)
    c9 = np.zeros((N, Tmax, 9), dtype=np.float32)
    for i in range(N):
        L = lengths[i]
        t = np.linspace(0, 1.5, L)
        th = 0.8 * np.sin(np.pi * t / 1.5) ** 2
        ph = 0.5 * np.sin(np.pi * t / 1.5) ** 2
        c9[i, :L, 0:3] = np.column_stack([np.sin(th), np.zeros(L), -np.cos(th)])
        c9[i, :L, 3:6] = np.column_stack([np.sin(th + ph), np.zeros(L), -np.cos(th + ph)])
        c9[i, :L, 6] = ph
        c9[i, :L, 7:9] = rng.normal(0, 2.0, (L, 2))

    priors = fkv.compute_v36_fk_priors(c9, lengths, hz=50)
    assert priors["fk_cont"].shape == (N, Tmax, 6)
    assert priors["fk_speed_raw"].shape == (N, Tmax)
    assert priors["fk_exc_norm"].shape == (N, Tmax)
    assert priors["fk_phase_oh"].shape == (N, Tmax, 3)
    assert priors["fk_scalars"].shape == (N, 2)
    for i in range(N):
        L = lengths[i]
        if L < Tmax:
            assert np.all(priors["fk_cont"][i, L:] == 0)
            assert np.all(priors["fk_phase_oh"][i, L:] == 0)
            assert np.all(priors["fk_exc_norm"][i, L:] == 0)

    # Fit-only scaler independence from held-out trials
    s1 = fkv.fit_v36_fk_scalers(priors, lengths, np.array([0, 1, 2, 3]))
    p2 = {k: v.copy() for k, v in priors.items()}
    p2["fk_cont"][5] *= 99.0
    p2["fk_scalars"][5] *= 99.0
    s2 = fkv.fit_v36_fk_scalers(p2, lengths, np.array([0, 1, 2, 3]))
    for k in ("fk_cont_v36", "fk_scalars_v36"):
        assert np.allclose(s1[k][0], s2[k][0]) and np.allclose(s1[k][1], s2[k][1])


def test_v36_student_forward_backward_and_init():
    SeqBranchEncoder = _load_seq_encoder()
    torch.manual_seed(3201)
    B, T, phys_dim = 4, 40, 12
    lengths = torch.tensor([40, 32, 28, 36], dtype=torch.int64)
    valid = torch.arange(T)[None, :] < lengths[:, None]
    fk_spd = torch.rand(B, T) * valid.float()
    fk_en = torch.linspace(0.0, 1.0, T)[None, :].expand(B, T).clone() * valid.float()
    fk_ph = torch.zeros(B, T, 3)
    fk_ph[:, :15, 0] = 1.0
    fk_ph[:, 15:25, 1] = 1.0
    fk_ph[:, 25:, 2] = 1.0
    batch = dict(
        common9=torch.randn(B, T, 9),
        common15=torch.randn(B, T, 15),
        emg6=torch.rand(B, T, 6),
        phys=torch.randn(B, phys_dim),
        task_id=torch.tensor([0, 1, 2, 0], dtype=torch.long),
        lengths=lengths,
        valid=valid,
        fk_speed_scaled=fk_spd,
        fk_speed_raw=fk_spd * 0.25,
        fk_exc_norm=fk_en,
        fk_phase_oh=fk_ph,
        fk_scalars_raw=torch.tensor([[1.0, 0.45]] * B),
        fk_scalars_z=torch.randn(B, 2),
        y_mu=torch.tensor([0.08, 1.0, 0.15]),
        y_sd=torch.tensor([0.05, 0.3, 0.10]),
        dense_sd=torch.tensor([0.05, 0.25]),
    )
    net = fkv.V36StudentNet(
        motion_ch=15, emg_ch=6, n_tasks=3, width=20, latent=24,
        n_trial_targets=3, phys_dim=phys_dim, use_emg=True, dropout=0.0,
        hz=50, seq_encoder_cls=SeqBranchEncoder,
    )
    net.eval()
    out = net(batch, "common15", "emg6")
    # At init: s_trial == 1.0, delta_v == 0.0, phase_resid == 0.0
    assert torch.allclose(out["speed_scale"], torch.ones(B, 1), atol=1e-5)
    assert torch.allclose(out["speed_resid"], torch.zeros(B, T), atol=1e-6)
    assert torch.allclose(out["phase_resid"], torch.zeros(B, T, 3), atol=1e-6)
    assert torch.allclose(out["pred_dense"][:, :, 1], fk_spd, atol=1e-5)
    assert torch.allclose(out["phase_logits"], 3.5 * fk_ph, atol=1e-5)
    assert out["recon_m"].shape == (B, T, 9)
    assert out["recon_e"].shape == (B, T, 6)
    assert out["pred_trial_z"].shape == (B, 3)

    # Verify boundary gate blocks early-Outward perturbation even when phase_head weights are nonzero
    with torch.no_grad():
        net.phase_head[-1].bias.fill_(5.0)
    out_p = net(batch, "common15", "emg6")
    # At frame 0 (exc_norm = 0.0), gate = sigmoid(-15) < 1e-6 -> phase_resid stays ~0!
    assert float(out_p["phase_resid"][:, 0, :].abs().max()) < 1e-4
    # Near frame 36 (exc_norm ~ 0.92), gate > 0.95 -> phase_resid can refine boundary!
    assert float(out_p["phase_resid"][0, 36, :].abs().min()) > 4.5

    # Verify gradients flow through every head
    net.train()
    out_t = net(batch, "common15", "emg6")
    loss = (out_t["pred_dense"].square().mean() + out_t["phase_logits"].square().mean()
            + out_t["pred_trial_z"].square().mean() + out_t["recon_m"].square().mean())
    loss.backward()
    assert net.phase_prior_gain.grad is not None and torch.isfinite(net.phase_prior_gain.grad)
    assert net.phase_head[-1].weight.grad is not None and torch.isfinite(net.phase_head[-1].weight.grad).all()
    assert net.speed_scale_head[-1].bias.grad is not None
    assert net.speed_resid_head[-1].weight.grad is not None
    assert net.trial_head[-1].weight.grad is not None


def test_real_v35_reference_integrity():
    if not V35_FK.exists():
        return
    manifest = json.loads((V35_FK / "experiment_manifest.json").read_text(encoding="utf-8"))
    payload = manifest["payload"]
    nb = json.loads((HERE / "Colab_Multitask_Distill_v3_6.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell2 = next(s for s in sources if s.startswith("# === Cell 2："))
    cell3 = next(s for s in sources if s.startswith("# === Cell 3："))
    folds = json.loads((V35_FK / "fold_splits.json").read_text(encoding="utf-8"))
    legacy = {k: v for k, v in payload["config"].items() if k != "FK_PRIOR"}
    info = eio.resolve_v35_reference(
        V35_FK, legacy, payload["config"]["FK_PRIOR"], payload["environment"],
        payload["data_sha256"], payload["cache_sha256"], folds,
        cell2, cell3, strict_env_match=True,
    )
    assert len(info["checkpoint_sha256"]) == 5
    cp1 = torch.load(V35_FK / "fold_01.pt", map_location="cpu", weights_only=False)
    loaded = eio.load_v35_reference(info, folds[0], cp1["scalers"])
    assert set(("teacher", "student_direct", "student_kd", "projector", "training")).issubset(loaded)
    # Confirm archived v3.5 FK_prior state_dict loads cleanly into our frozen FKPriorStudentNet!
    SeqBranchEncoder = _load_seq_encoder()
    phys_dim = len(legacy["active_phys_cols"])
    v35_net = fkv.FKPriorStudentNet(
        fkv.V35_FK_MOTION_DIM, 6, 3, 20, 24, 3, phys_dim, True, 0.25, seq_encoder_cls=SeqBranchEncoder
    )
    v35_net.load_state_dict(loaded["student_kd"])


def test_sparc_eval_matches_real_v35(tmp_path):
    if not V35_FK.exists() or not (V35_COMP / "sparc_ranking_comparison.csv").exists():
        return
    (tmp_path / "V35_ref").symlink_to(V35_FK)
    out_df = sparc_eval.evaluate_variant_sparc_ranking(tmp_path, variants=("V35_ref",))
    ref = pd.read_csv(V35_COMP / "sparc_ranking_comparison.csv")
    ref = ref[(ref.task == "BA") & (ref.phase == "Outward") & (ref.variant == "FK_prior")]
    for sub in ("all", "stable40"):
        got = out_df[(out_df.task == "BA") & (out_df.phase == "Outward") & (out_df.subset == sub)
                     & (out_df.boundary == "predicted") & (out_df.variant == "V35_ref")].iloc[0]
        exp = ref[(ref.subset == sub) & (ref.boundary == "predicted")].iloc[0]
        assert got["pairs"] == exp["pairs"]
        assert np.isclose(got["agreement"], exp["agreement"], atol=1e-6)


def test_notebook_end_to_end_wiring_and_symbols(tmp_path):
    """Execute notebook Cells 0..8, verify V35_ref load + FK_v36 predict + 1-epoch smoke run."""
    nb = json.loads((HERE / "Colab_Multitask_Distill_v3_6.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__"}
    cell0 = code_cells[0].replace('OUT_ROOT = Path("runs")', f'OUT_ROOT = Path({str(tmp_path)!r})')
    cell0 = cell0.replace('Path("../../emg_dataset")', f'Path({str(ROOT / "emg_dataset")!r})')
    cell0 = cell0.replace('Path("../../model_results/v3_5_BA_HM_HH_emg6_split3201_student3201_r01/FK_prior")', f'Path({str(V35_FK)!r})')
    exec(cell0, ns)
    for src in code_cells[1:9]:
        exec(src, ns)

    h = ns["audit_code_hash"](ns, ns["LOGIC_NAMES"])
    assert isinstance(h, str) and len(h) == 64

    ns["FK_PRIORS_V35"] = ns["compute_v35_fk_priors"](ns["COMMON9"], ns["LENGTHS"], hz=ns["HZ"])
    ns["FK_PRIORS_V36"] = ns["compute_v36_fk_priors"](ns["COMMON9"], ns["LENGTHS"], hz=ns["HZ"])
    spec = ns["FOLD_PLAN"][0]
    fit_idx = np.flatnonzero(np.isin(ns["SUBJECTS"], spec["fit_subjects"]))
    val_idx = np.flatnonzero(np.isin(ns["SUBJECTS"], spec["validation_subjects"]))
    te_idx = np.flatnonzero(np.isin(ns["SUBJECTS"], spec["test_subjects"]))[:4]
    base_sc = ns["fit_fold_scalers"](fit_idx)
    sc35 = dict(base_sc, **ns["fit_v35_fk_scalers"](ns["FK_PRIORS_V35"], ns["LENGTHS"], fit_idx))
    sc36 = dict(base_sc, **ns["fit_v36_fk_scalers"](ns["FK_PRIORS_V36"], ns["LENGTHS"], fit_idx))

    if V35_FK.exists():
        folds = json.loads((V35_FK / "fold_splits.json").read_text(encoding="utf-8"))
        cell2 = next(s for s in code_cells if s.startswith("# === Cell 2："))
        cell3 = next(s for s in code_cells if s.startswith("# === Cell 3："))
        info = ns["resolve_v35_reference"](
            V35_FK, ns["v36_legacy_config"](), ns["v35_fk_prior_protocol"](),
            ns["v36_environment"](), ns["RAW_DATA_HASH"], ns["CACHE_HASH"],
            folds, cell2, cell3, strict_env_match=False,
        )
        assert len(info["checkpoint_sha256"]) == 5
        loaded = ns["load_v35_reference"](info, spec, sc35)
        st35, _ = ns["make_v35_student"](3201)
        st35.load_state_dict(loaded["student_kd"])
        tr35, dns35, ph35, emb35 = ns["predict_model"](st35, te_idx, sc35, "common13", "emg6")
        assert tr35.shape == (4, 3) and np.isfinite(tr35).all() and np.isfinite(dns35).all()

    st36, proj36 = ns["make_v36_student"](3201)
    tr36, dns36, ph36, emb36 = ns["predict_model"](st36, te_idx, sc36, "common15", "emg6")
    assert tr36.shape == (4, 3) and dns36.shape[0] == 4 and dns36.shape[2] == 2
    assert ph36.shape[0] == 4 and emb36.shape == (4, 72)
    assert np.isfinite(tr36).all() and np.isfinite(dns36).all()

    # 1-epoch smoke run of train_v36_student + clean_diagnostic (discarded in tmp_path)
    ns["OUT_DIR"] = tmp_path / "smoke_v36"
    ns["CONS_WEIGHT"] = ns["V36_CONS_WEIGHT"]
    teacher = ns["make_models"](3201, 3201)[0]
    teacher.eval()
    ns["clean_diagnostic"](st36, spec, sc36, "FK_v36", motion_key="common15")
    assert (ns["OUT_DIR"] / "diagnostics" / "fold_01_FK_v36_clean_fit_val.csv").exists()
    trained = ns["train_v36_student"](
        st36, fit_idx, val_idx, sc36, epochs=1, seed=3201,
        teacher=teacher, projector=proj36, fold_label="F1/5", fold_number=1, fold_spec=spec,
    )
    assert trained.audit_training["epochs_ran"] == 1
    assert trained.audit_training["best_epoch"] == 1
    assert (ns["OUT_DIR"] / "training_history" / "fold_01_Student_KD.csv").exists()
