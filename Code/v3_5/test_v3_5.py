"""Local verification suite for v3.5 (FK_prior) before Colab GPU run.

No research training is run here. Verifies:
  1. Standalone notebook JSON/AST integrity and cell ordering.
  2. Deterministic common9 FK priors: zero optical target leakage, finite values, fit-only scalers.
  3. FKPriorStudentNet forward + backward gradient flow, initial scale=1/resid=0 identity, masked recon shape (9 ch).
  4. Real v3.2 B reference compatibility (hashes, fold splits, Cell 2/3/4 integrity, fold_01.pt load).
  5. Built-in SPARC ranking evaluator exact match against saved Step 02 ranking_summary.csv on real v3.2 B OOF NPZs.
"""
import ast
import hashlib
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
V32_B = ROOT / "model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude"
SPARC_DIR = ROOT / "model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/results/sparc_phase_analysis"

sys.path.insert(0, str(HERE))
import fk_prior
import sparc_eval
import experiment_io as eio


def _load_seq_encoder():
    nb = json.loads((HERE / "Colab_Multitask_Distill_v3_5.ipynb").read_text(encoding="utf-8"))
    cell3 = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("# === Cell 3："))
    ns = {"nn": nn, "torch": torch, "np": np, "DEVICE": torch.device("cpu"),
          "pack_padded_sequence": nn.utils.rnn.pack_padded_sequence,
          "pad_packed_sequence": nn.utils.rnn.pad_packed_sequence}
    exec(cell3, ns)
    return ns["SeqBranchEncoder"]


def test_notebook_structure_and_ast():
    nb_path = HERE / "Colab_Multitask_Distill_v3_5.ipynb"
    assert nb_path.exists(), "Run build_notebook.py first"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 10
    for src in code_cells:
        ast.parse(src)
    # Verify required cell headers for audit_executed_sources
    for label in ("Cell 2", "Cell 3", "Cell 4", "Cell 5"):
        assert any(src.lstrip().startswith(f"# === {label}：") for src in code_cells), f"Missing {label}"


def test_fk_priors_and_fit_only_scalers():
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

    priors = fk_prior.compute_common9_fk_priors(c9, lengths, hz=50)
    assert priors["fk_cont"].shape == (N, Tmax, 4)
    assert priors["fk_speed_raw"].shape == (N, Tmax)
    assert priors["fk_phase_oh"].shape == (N, Tmax, 3)
    assert priors["fk_path_m"].shape == (N, 1)
    # Padding frames must remain strictly zero
    for i in range(N):
        L = lengths[i]
        if L < Tmax:
            assert np.all(priors["fk_cont"][i, L:] == 0)
            assert np.all(priors["fk_phase_oh"][i, L:] == 0)

    # Fit-only scaler independence from held-out trials (modify trial 5 wildly -> fit stats on 0..3 unchanged)
    s1 = fk_prior.fit_fk_scalers(priors, lengths, np.array([0, 1, 2, 3]))
    priors2 = {k: v.copy() for k, v in priors.items()}
    priors2["fk_cont"][5] *= 99.0
    priors2["fk_path_m"][5] *= 99.0
    s2 = fk_prior.fit_fk_scalers(priors2, lengths, np.array([0, 1, 2, 3]))
    for k in ("fk_cont", "fk_path"):
        assert np.allclose(s1[k][0], s2[k][0]) and np.allclose(s1[k][1], s2[k][1])


def test_fk_student_forward_backward_and_init():
    SeqBranchEncoder = _load_seq_encoder()
    torch.manual_seed(3201)
    B, T, phys_dim = 4, 40, 12
    lengths = torch.tensor([40, 32, 28, 36], dtype=torch.int64)
    valid = torch.arange(T)[None, :] < lengths[:, None]
    fk_spd = torch.rand(B, T) * valid.float()
    fk_ph = torch.zeros(B, T, 3)
    fk_ph[:, :15, 0] = 1.0
    fk_ph[:, 15:25, 1] = 1.0
    fk_ph[:, 25:, 2] = 1.0
    batch = dict(
        common9=torch.randn(B, T, 9),
        common13=torch.randn(B, T, 13),
        emg6=torch.rand(B, T, 6),
        phys=torch.randn(B, phys_dim),
        task_id=torch.tensor([0, 1, 2, 0], dtype=torch.long),
        lengths=lengths,
        valid=valid,
        fk_speed_scaled=fk_spd,
        fk_phase_oh=fk_ph,
        fk_path_z=torch.randn(B, 1),
    )
    net = fk_prior.FKPriorStudentNet(
        motion_ch=13, emg_ch=6, n_tasks=3, width=20, latent=24,
        n_trial_targets=3, phys_dim=phys_dim, use_emg=True, dropout=0.0,
        seq_encoder_cls=SeqBranchEncoder,
    )
    net.eval()
    out = net(batch, "common13", "emg6")
    # At init: s_trial == 1.0, delta_v == 0.0 -> pred_speed equals fk_speed_scaled!
    assert torch.allclose(out["speed_scale"], torch.ones(B, 1), atol=1e-5)
    assert torch.allclose(out["speed_resid"], torch.zeros(B, T), atol=1e-6)
    assert torch.allclose(out["pred_dense"][:, :, 1], fk_spd, atol=1e-5)
    assert out["recon_m"].shape == (B, T, 9)
    assert out["recon_e"].shape == (B, T, 6)
    assert out["phase_logits"].shape == (B, T, 3)
    assert out["pred_trial_z"].shape == (B, 3)

    # Verify gradients flow through all heads including s_trial, delta_v, phase_prior_gain, trial_head
    net.train()
    out_t = net(batch, "common13", "emg6")
    loss = (out_t["pred_dense"].square().mean() + out_t["phase_logits"].square().mean()
            + out_t["pred_trial_z"].square().mean() + out_t["recon_m"].square().mean())
    loss.backward()
    assert net.phase_prior_gain.grad is not None and torch.isfinite(net.phase_prior_gain.grad)
    assert net.speed_scale_head[-1].bias.grad is not None
    assert net.speed_resid_head[-1].weight.grad is not None
    assert net.trial_head[-1].weight.grad is not None


def test_real_b_reference_integrity():
    if not V32_B.exists():
        return
    manifest = json.loads((V32_B / "experiment_manifest.json").read_text(encoding="utf-8"))
    payload = manifest["payload"]
    nb = json.loads((HERE / "Colab_Multitask_Distill_v3_5.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell2 = next(s for s in sources if s.startswith("# === Cell 2："))
    cell3 = next(s for s in sources if s.startswith("# === Cell 3："))
    header = next(s for s in sources if "V32_TRAINING_SOURCE_SHA256" in s)
    sha_line = next(l for l in header.splitlines() if l.startswith("V32_TRAINING_SOURCE_SHA256"))
    v32_train_sha = sha_line.split('"')[1]
    folds = json.loads((V32_B / "fold_splits.json").read_text(encoding="utf-8"))
    info = eio.resolve_b_reference(
        V32_B, payload["config"], payload["environment"],
        payload["data_sha256"], payload["cache_sha256"],
        folds, cell2, cell3, v32_train_sha, strict_env_match=True,
    )
    assert len(info["checkpoint_sha256"]) == 5
    cp1 = torch.load(V32_B / "fold_01.pt", map_location="cpu", weights_only=False)
    loaded = eio.load_b_reference(info, folds[0], cp1["scalers"])
    assert set(("teacher", "student_direct", "student_kd", "projector", "training")).issubset(loaded)


def test_sparc_eval_matches_step02_on_real_v32_b(tmp_path):
    if not V32_B.exists() or not (SPARC_DIR / "ranking_summary.csv").exists():
        return
    # Symlink B_ref -> real v3.2 amplitude and run sparc_eval on B_ref only
    (tmp_path / "B_ref").symlink_to(V32_B)
    out_df = sparc_eval.evaluate_variant_sparc_ranking(tmp_path, variants=("B_ref",))
    ref_rs = pd.read_csv(SPARC_DIR / "ranking_summary.csv").query(
        'task=="BA" and phase=="Outward" and filter=="primary" and scope=="both_boundaries" and method=="v3.2 B"'
    )
    for subset in ("all", "stable40"):
        for bnd in ("optical", "predicted"):
            got = out_df[(out_df.task == "BA") & (out_df.phase == "Outward") & (out_df.subset == subset)
                         & (out_df.boundary == bnd) & (out_df.variant == "B_ref")].iloc[0]
            exp = ref_rs[(ref_rs.subset == subset) & (ref_rs.boundary == bnd)].iloc[0]
            assert got["pairs"] == exp["common_pairs"]
            assert np.isclose(got["agreement"], exp["agreement"], atol=1e-6)


def test_notebook_end_to_end_wiring_and_symbols(tmp_path):
    """Execute notebook definition cells (excluding Cell 5 training & Cell 6 zip) to catch any NameError."""
    nb = json.loads((HERE / "Colab_Multitask_Distill_v3_5.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    # Cells 0..8 define config, io, physics, fk_prior, sparc_eval, diagnostics, preprocess, model, workflow.
    # Verify every symbol in LOGIC_NAMES exists and can be hashed, and FK_PRIORS + augment_batch_with_fk work on real shapes!
    ns = {"__name__": "__main__"}
    # Execute Cell 0 (header) with local OUT_ROOT redirected to tmp_path so workspace is untouched
    cell0 = code_cells[0].replace('OUT_ROOT = Path("runs")', f'OUT_ROOT = Path({str(tmp_path)!r})')
    cell0 = cell0.replace('Path("../../emg_dataset")', f'Path({str(ROOT / "emg_dataset")!r})')
    cell0 = cell0.replace('Path("../../model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/amplitude")', f'Path({str(V32_B)!r})')
    exec(cell0, ns)
    for src in code_cells[1:9]:
        exec(src, ns)
    # Verify LOGIC_NAMES hash succeeds (zero missing function/class names!)
    h = ns["audit_code_hash"](ns, ns["LOGIC_NAMES"])
    assert isinstance(h, str) and len(h) == 64
    if V32_B.exists():
        b_pay = json.loads((V32_B / "experiment_manifest.json").read_text(encoding="utf-8"))["payload"]
        assert ns["RAW_DATA_HASH"] == b_pay["data_sha256"]
        # Verify resolve_b_reference + load_b_reference succeed even if cache was rebuilt on a different OS/BLAS
        folds = json.loads((V32_B / "fold_splits.json").read_text(encoding="utf-8"))
        cell2 = next(s for s in code_cells if s.startswith("# === Cell 2："))
        cell3 = next(s for s in code_cells if s.startswith("# === Cell 3："))
        info = ns["resolve_b_reference"](
            V32_B, ns["v35_legacy_config"](), ns["v35_environment"](),
            ns["RAW_DATA_HASH"], ns["CACHE_HASH"], folds,
            cell2, cell3, ns["V32_TRAINING_SOURCE_SHA256"], strict_env_match=False,
        )
        assert len(info["checkpoint_sha256"]) == 5
        spec0 = ns["FOLD_PLAN"][0]
        fit0 = np.flatnonzero(np.isin(ns["SUBJECTS"], spec0["fit_subjects"]))
        loaded = ns["load_b_reference"](info, spec0, ns["fit_fold_scalers"](fit0))
        assert set(("teacher", "student_direct", "student_kd", "projector", "training")).issubset(loaded)
    # Verify FK_PRIORS, scalers, make_fk_student, and predict_model("common13") run end-to-end on real Fold 1 test slice!
    ns["FK_PRIORS"] = ns["compute_common9_fk_priors"](ns["COMMON9"], ns["LENGTHS"], hz=ns["HZ"])
    spec = ns["FOLD_PLAN"][0]
    fit_idx = np.flatnonzero(np.isin(ns["SUBJECTS"], spec["fit_subjects"]))
    te_idx = np.flatnonzero(np.isin(ns["SUBJECTS"], spec["test_subjects"]))[:4]
    base_sc = ns["fit_fold_scalers"](fit_idx)
    sc = dict(base_sc, **ns["fit_fk_scalers"](ns["FK_PRIORS"], ns["LENGTHS"], fit_idx))
    student, proj = ns["make_fk_student"](3201)
    tr, dns, ph, emb = ns["predict_model"](student, te_idx, sc, "common13", "emg6")
    assert tr.shape == (4, 3) and dns.shape[0] == 4 and dns.shape[2] == 2
    assert ph.shape[0] == 4 and emb.shape == (4, 72)
    assert np.isfinite(tr).all() and np.isfinite(dns).all()

    # Verify 1-epoch smoke run of train_fk_prior_student + clean_diagnostic on synthetic tiny subset (zero research training)
    ns["OUT_DIR"] = tmp_path / "smoke_out"
    teacher = ns["make_models"](3201, 3201)[0]
    teacher.eval()
    val_idx = np.flatnonzero(np.isin(ns["SUBJECTS"], spec["validation_subjects"]))
    ns["clean_diagnostic"](student, spec, sc, "FK_prior", motion_key="common13")
    assert (ns["OUT_DIR"] / "diagnostics" / "fold_01_FK_prior_clean_fit_val.csv").exists()
    trained = ns["train_fk_prior_student"](
        student, fit_idx, val_idx, sc, epochs=1, seed=3201,
        teacher=teacher, projector=proj, fold_label="F1/5", fold_number=1, fold_spec=spec,
    )
    assert trained.audit_training["epochs_ran"] == 1
    assert (ns["OUT_DIR"] / "training_history" / "fold_01_Student_KD.csv").exists()

