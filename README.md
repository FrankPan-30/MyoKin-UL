# MyoKin-UL

**sEMG–Kinematic Learning for Post-Stroke Upper-Limb Movement Assessment**

**中文：融合表面肌电与运动学的卒中后上肢运动评估研究。**

MyoKin-UL brings together public-data processing, movement segmentation, multimodal representation learning, acquisition firmware, and desktop visualization for upper-limb movement assessment after stroke. The name combines **Myo** (muscle activity), **Kin** (kinematics), and **UL** (upper limb).

The repository contains research code, experiment configurations, saved results, supporting data, and acquisition prototypes. Its scope extends beyond the original ball-task data-curation workflow.

## Start here

| Goal | Entry point |
|---|---|
| Understand the learning experiments | [Model experiment record](Code/EXPERIMENT.md) |
| Run the current three-arm experiment | [v3.2 instructions](Code/v3_2/README.md) · [standalone notebook](Code/v3_2/Colab_Multitask_Distill_v3_2.ipynb) |
| Inspect the latest saved comparisons | [v3.2 results](model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/) · [physical comparisons](model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/comparison/physical_comparison.csv) · [scalar safeguards](model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/comparison/scalar_safeguards.csv) |
| Use the current acquisition prototype | [Hardware and acquisition overview](IMU/README.md) · [IMU Render Lab](IMU/Code/BME3201_IMU_Render_Lab/README.md) |
| Explore the broader desktop interface | [Motion Lab](Code/motion-lab/README.md) |
| Reproduce the original BA curation and replay | [Archived BA workflow](docs/BA_DATASET_WORKFLOW.md) · [replay HTML](ba_output/replay.html) |
| Browse earlier feature exploration | [Analysis index](analysis/README.md) |
| Find source literature | [Reference index](papers/README.md) |

## Research scope

The project studies three complementary aspects of upper-limb movement:

- **Movement pattern:** wrist-path characteristics, joint excursions, trunk motion, and shoulder-related compensation proxies.
- **Control and continuity:** movement phases, execution time, smoothness, and shoulder–elbow coordination.
- **Muscle recruitment and coordination:** six-channel sEMG activity, co-activation, and task-dependent recruitment patterns.

The current modeling work uses the following tasks:

| Code | Task |
|---|---|
| BA | Ball task: grasping and transfer |
| HM | Hand to mouth |
| HH | Hand to head |

## Data and sensing

### Public-data experiments

The source collection contains **20 participants: 10 healthy participants and 10 participants with stroke**. The original MAT files are retained in [emg_dataset](emg_dataset/). The current BA/HM/HH modeling snapshot contains **438 usable trials**: BA 149, HM 145, and HH 144. Repeated trials and two arms from the same participant remain grouped during participant-level cross-validation.

The source data include sEMG and optical motion capture. Current models select six muscles: **BB, TB, AD, MD, FCR, and ECR**. Student kinematic inputs are derived from optical measurements to match the intended wearable feature interface; transfer to actual IMU recordings is a separate validation task.

Data provenance: [Figshare collection](https://doi.org/10.6084/m9.figshare.c.7720187.v1) · [Lucchetti et al., Scientific Data, 2025](https://doi.org/10.1038/s41597-025-06174-3) · [authors' MATLAB visualization code](https://doi.org/10.6084/m9.figshare.28596131.v1). Cite the original providers when using their data. Third-party data and papers retain their source-specific terms.

### Acquisition prototype

The current hardware path uses an **ESP32-S3**, an **ADS1298 acquisition front end**, six sEMG channels, and three IMUs placed on the trunk, upper arm, and forearm. Current firmware targets nominal **1 kSPS per EMG channel** and **100 Hz IMU acquisition**, with MCU timing information, sequence tracking, and native-rate exports.

See [IMU/README.md](IMU/README.md) for the current firmware, calibration records, timing semantics, and bench evidence. Hardware validation is currently bench-level; physiological acquisition and prospective clinical use with this prototype remain unvalidated.

## Modeling and evaluation

The learning pipeline uses a multimodal teacher and a compact student based on **1D CNN + BiLSTM** encoders. The teacher uses richer optical kinematic information with sEMG; the student uses the wearable-corresponding kinematic features with sEMG.

Saved outputs cover:

- Frame-level trunk-displacement magnitude, wrist-speed magnitude, and movement-phase predictions.
- Trial-level wrist-path length, peak trunk displacement, and a geometric trunk-compensation proxy.
- Exploratory participant-level group classification and L_CA capacity-category readouts.

Evaluation uses **five participant-disjoint folds**. Training/validation/test assignments, normalization parameters, model checkpoints, predictions, training histories, and configuration/data fingerprints are retained with each experiment.

### Current experiment snapshot: v3.2

| Arm | Change |
|---|---|
| A — baseline | Original student training objective |
| B — amplitude | Additional supervision of curve-integrated wrist path and curve-derived peak trunk displacement |
| C — amplitude + consistency | B plus a soft agreement term between curve-derived quantities and scalar outputs |

For the saved single-seed run, subject-macro curve-integrated wrist-path MAE was **22.57 / 19.19 / 19.91 cm** for A/B/C. B improved this curve-derived measure, while the original scalar wrist-path MAE was **9.09 / 9.27 / 9.34 cm**. This is a trade-off rather than a uniform improvement. The amplitude-supervised variant is the current improvement direction; preserving scalar accuracy remains an explicit development target.

These values describe this recorded public-data experiment. They are not a clinical validation or an independent estimate of diagnostic performance. Detailed conditions and comparisons are available in the [saved results](model_results/v3_2_BA_HM_HH_emg6_split3201_student3201_r01/).

### Keep protocol versions separate

The original BA workflow uses object/hand trajectories to estimate **REST / REACH / LIFT_TRANSFER / RETURN**. The current multitask models use optical excursion-based **Outward / Apex / Return** proxy labels. Acquisition applications also support their own event markers and exploratory scoring rules. These definitions are versioned separately; phase labels, scores, and metrics should be interpreted with their own protocol documentation.

The current model outputs displacement/speed magnitudes and path length, not complete predicted XYZ trajectories. Desktop demonstration scores and public-data model metrics are separate outputs.

## Repository layout

```text
Code/
  v1/                 Early BA models and interpretable features
  v2/                 Second-generation model experiments
  v3/                 v3 / v3.1 experiments and supporting analysis
  v3_2/               Curve-amplitude and physical-consistency experiments
  motion-lab/         Desktop visualization and review interface
  runs/               Earlier pilot and feature-analysis outputs
  EXPERIMENT.md       Model-development history
  TODO.md             Model-development work queue
IMU/                  Firmware, acquisition interface, calibration and bench evidence
emg_dataset/          Original third-party MAT files
model_results/        Saved model outputs and reproducibility artifacts
ba_analysis/          Original BA reading, segmentation and replay scripts
ba_output/            BA trial/phase tables and self-contained replay
analysis/             Earlier offline feature-exploration routes
papers/               Supporting literature and source references
docs/                 Archived detailed workflow documentation
```

Historical directory, package, and experiment names are retained to preserve reproducibility.

## Getting started

```bash
git clone https://github.com/FrankPan-30/MyoKin-UL.git
cd MyoKin-UL
```

**Modeling:** open the [standalone v3.2 notebook](Code/v3_2/Colab_Multitask_Distill_v3_2.ipynb) in Colab and follow its [instructions](Code/v3_2/README.md). Confirm the data and reference-checkpoint paths before running. Compatible completed baselines can be reused; the notebook records when a new baseline is required.

**Acquisition:** follow [IMU Render Lab](IMU/Code/BME3201_IMU_Render_Lab/README.md). Its Node.js application, firmware protocol, sensor calibration, and timing documentation are maintained together.

**Original BA processing:** use the commands and field definitions in the [archived BA workflow](docs/BA_DATASET_WORKFLOW.md). This preserves the original 149-trial curation, phase tables, and replay instructions without treating them as the entry point for every project component.

Please refer to the documentation for the specific component instead of assuming one environment or one phase definition applies to the entire repository.
