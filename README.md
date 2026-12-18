# EEG Ternary Classification: Leakage- and Modality-Controlled Evaluation

Code and results for the manuscript *"Ternary EEG Classification of Healthy, Epileptogenic-Zone Interictal and Ictal Segments Using DWT Denoising and a Hybrid EEGNet+BiLSTM+PSD Network: A Leakage- and Modality-Controlled Evaluation"* (B. Vijitha and Chiranjeevi Manike, SR University).

The pipeline classifies single-channel EEG segments of the Bonn-derived *Epileptic Seizure Recognition* benchmark into three classes:

| Class | Kaggle label | Bonn set | Recording |
|---|---|---|---|
| Non-Seizure | 5 | A | scalp, healthy volunteers (eyes open) |
| Pre-Seizure (epileptogenic-zone interictal) | 2 | D | intracranial, seizure-free intervals |
| Seizure | 1 | E | intracranial, ictal |

"Pre-Seizure" is a tissue-state class defined by recording location. It carries no information about the time to the next seizure, so this is **not** a seizure-prediction system.

![Pipeline](figures/figure1_pipeline.png)

## Contents

| File | What it is |
|---|---|
| `eeg_seizure_revised_cpu.py` | Full pipeline (CPU only): data loading, recording-level split, DWT, optional GAN, PSD, model, evaluation, all experiments |
| `eeg-seizure-revised-cpu.ipynb` | The same code as a notebook |
| `make_schematics.py` | Draws Figure 1 (pipeline) and Figure 5 (architecture) |
| `requirements.txt` | Python packages |
| `results/` | Results of the run reported in the paper (metrics, predictions, CV, ablation, GAN quality) |
| `figures/` | Figures of the paper produced by the code |

Trained model files (`best_model.keras`, about 5 MB each) are not included; the code recreates them.

## Data

Download `Epileptic Seizure Recognition.csv` from Kaggle (<https://www.kaggle.com/datasets/yasserhessein/epileptic-seizure-recognition>) and either place it next to the script or set `DATA_PATH` at the top of the script.

The file has 11,500 rows of 178 samples. Each row is a 1.025-s chunk, sampled at 173.61 Hz, of one of 500 Bonn recordings (100 per set, 23 chunks each). The row identifier `X{chunk}.{recording}` is used to keep all chunks of a recording in the same partition; the script checks this grouping on load.

Original source: Andrzejak R.G. et al., *Phys. Rev. E* 64, 061907 (2001), <https://doi.org/10.1103/PhysRevE.64.061907>.

## Running

```bash
pip install -r requirements.txt
python eeg_seizure_revised_cpu.py
```

Settings are at the top of the script:

- `FAST = True` runs a short smoke test (a few epochs) to check the installation.
- `EXPERIMENTS` selects the runs:
  - `main`: Non-Seizure = label 5, recording-level split, GAN augmentation on
  - `no_gan`: as `main` without GAN augmentation
  - `within_modality`: Non-Seizure = label 3 (Set C, intracranial), so all classes are intracranial
  - `segment_split`: as `main` with a segment-level split (leakage comparison)
  - `original`: the protocol of the first submission, for reference only
- `RUN_CV`, `RUN_ABLATION`, `RUN_DQN` switch the extra analyses of the `main` run.

The full set of four experiments takes a few hours on a laptop CPU. Outputs go to `./results/`, one folder per experiment, plus `summary_all_experiments.csv`.

## Evaluation protocol

- Recording-level 70/15/15 split (210 / 45 / 45 recordings); GANs are trained on the training partition only, and validation and test data are real recordings only.
- The Pre-Seizure decision threshold is tuned on the validation partition.
- All test metrics come from one saved set of test predictions (`test_predictions.csv`).
- 95% confidence intervals: cluster bootstrap (1,000 resamples) over recordings, stratified by class.
- 5-fold cross-validation with `StratifiedGroupKFold` (groups = recordings), lighter model.
- Ablation: measured on the test partition (light model).

## Results of the reported run

| Run | Accuracy % (95% CI) | Macro-F1 % | Macro AUC % (95% CI) |
|---|---|---|---|
| main | 91.88 (88.31–95.36) | 91.91 | 97.84 (96.38–99.17) |
| no_gan | 92.56 (89.66–95.27) | 92.56 | 98.74 (97.88–99.44) |
| within_modality | 74.69 (71.01–79.13) | 74.02 | 89.02 (86.62–91.48) |
| segment_split | 93.04 (91.14–94.85) | 93.04 | 98.54 (97.87–99.12) |

Values are from `results/summary_all_experiments.csv`. Retraining on another machine or TensorFlow version can give slightly different numbers.

## Software

Tested with Python 3.13, TensorFlow (CPU) 2.22.0, PyWavelets 1.8.0, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, Matplotlib 3.11.2 and seaborn 0.13.2.

## Citation

If you use this code, please cite the paper (details to be added on publication).
