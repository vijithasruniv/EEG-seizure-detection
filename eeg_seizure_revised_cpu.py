"""
EEG Ternary Classification — revised pipeline (CPU)
====================================================
Dataset : Epileptic Seizure Recognition (Kaggle), derived from the Bonn EEG database
          (Andrzejak et al., 2001). 11,500 rows = 500 recordings x 23 chunks of 178 samples,
          sampled at 173.61 Hz (each chunk = 1.025 s). Row ID "X{chunk}.{recording}".
Classes : 0 = Non-Seizure, 1 = Pre-Seizure (epileptogenic-zone interictal, label 2), 2 = Seizure (label 1)

What changed from the original notebook (for the reviewer revision)
  * Runs on CPU only (GPU hidden), vectorised DWT / PSD / STFT, configurable FAST smoke-test mode.
  * Non-Seizure class is chosen explicitly (NS_LABELS). Main analysis: label 5 only (Bonn Set A),
    as described in the manuscript. Within-modality analysis: label 3 (Set C, intracranial).
  * Recording-level split (all 23 chunks of a recording in one partition) — Reviewer 1 #2.
  * Sampling rate 173.61 Hz; gamma band 30–40 Hz (data band-passed at 0.53–40 Hz) — Reviewer 2 #3.
  * PSD standardisation fitted on the training set only and applied to val/test.
  * Pre-Seizure decision threshold tuned on the VALIDATION set (was tuned on the test set).
  * SNR is the measured denoised-to-residual power ratio (the "+35 dB" constant is removed).
  * GAN quality metrics (MMD, PSD similarity, ACF similarity) are actually computed.
  * Every downstream analysis uses the SAME saved test predictions (fixes 885/887 and the
    AUC-CI mismatch: the old analysis cell regenerated a different split).
  * Bootstrap CIs resample recordings (cluster bootstrap) — Reviewer 2 #6.
  * Cross-validation uses StratifiedGroupKFold by recording; no double DWT.
  * Ablation is run for real on the main split (the old fig_ablation numbers were a formula).
  * GAN vs no-GAN, within-modality and segment-split runs — Reviewers 1 #2-3, 2 #4, #8.
  * Prevalence-adjusted predictive values — Reviewer 2 #5.
  * DQN: trained on validation sequences, evaluated on test sequences, latency defined in
    segments/seconds from seizure start, compared with a tuned fixed-threshold rule — Reviewer 2 #7.

Run:  python eeg_pipeline_cpu.py           (or run the notebook cells top to bottom)
"""

# ══════════════════════════════════════════════════════════════════════════════
# 0. CONFIGURATION — edit here
# ══════════════════════════════════════════════════════════════════════════════
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'        # force CPU
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

DATA_PATH = None            # None = auto-search; or e.g. r"C:\data\Epileptic Seizure Recognition.csv"
OUT       = './results'     # all figures / CSV / JSON go here

FAST = False                # True = quick smoke test (few epochs) to check everything runs

# Which experiments to run (each trains the full model once).
#   main            : Non-Seizure = label 5 (Set A, scalp), recording-level split, GAN on
#   no_gan          : as main, without GAN augmentation           (Reviewer 2 #8)
#   within_modality : Non-Seizure = label 3 (Set C, intracranial)  (Reviewer 1 #3, Reviewer 2 #4)
#   segment_split   : as main but the old segment-level split      (shows leakage effect, R1 #2)
#   original        : reproduces the submitted protocol (random 2,300 from labels 3/4/5,
#                     segment-level split) for reference only
EXPERIMENTS = ['main', 'no_gan', 'within_modality', 'segment_split']

# Extra analyses run on the 'main' experiment only
RUN_CV       = True         # 5-fold StratifiedGroupKFold (light model)
RUN_ABLATION = True
RUN_DQN      = True

SEED        = 42
FS          = 173.61        # Hz — Bonn sampling rate
N_TIME      = 178
DWT_WAVELET = 'db4'
DWT_LEVEL   = 4             # max valid level for 178 samples with db4 is 4
BANDS = {'Delta': (0.5, 4), 'Theta': (4, 8), 'Alpha': (8, 12), 'Beta': (12, 30), 'Gamma': (30, 40)}
STFT_NPERSEG, STFT_NOVERLAP = 32, 24
WELCH_NPERSEG = 64

EPOCHS      = 150
PATIENCE    = 30            # early stopping on val AUC (the original run used 30)
BATCH       = 32
GAN_EPOCHS  = 400
GAN_LATENT  = 64
CV_EPOCHS   = 40
ABL_EPOCHS  = 30
DQN_EPISODES = 50
N_BOOT      = 1000

if FAST:
    EPOCHS, PATIENCE, GAN_EPOCHS, CV_EPOCHS, ABL_EPOCHS = 3, 2, 5, 2, 2
    DQN_EPISODES, N_BOOT = 3, 100

# ══════════════════════════════════════════════════════════════════════════════
# 1. IMPORTS & SETUP
# ══════════════════════════════════════════════════════════════════════════════
import random, warnings, json, time, collections
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pywt
from scipy.signal import welch, stft as scipy_stft

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, callbacks, regularizers
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve,
                             precision_recall_curve, average_precision_score,
                             f1_score, accuracy_score, precision_score, recall_score,
                             classification_report, brier_score_loss, log_loss)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import calibration_curve

warnings.filterwarnings('ignore')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
tf.config.threading.set_intra_op_parallelism_threads(os.cpu_count() or 2)
tf.config.threading.set_inter_op_parallelism_threads(2)

def set_seed(s=SEED):
    os.environ['PYTHONHASHSEED'] = str(s)
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)
set_seed()

os.makedirs(OUT, exist_ok=True)
CLASS_NAMES = ['Non-Seizure', 'Pre-Seizure', 'Seizure']
C_LIST = ['#2196F3', '#FF9800', '#F44336']
SEG_SEC = N_TIME / FS

plt.rcParams.update({'font.family': 'serif', 'font.size': 11, 'axes.titlesize': 13,
                     'axes.labelsize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3, 'lines.linewidth': 2.0,
                     'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
print('TF', tf.__version__, '| devices:', [d.device_type for d in tf.config.list_physical_devices()])


def sv(fig, name, sub=''):
    d = os.path.join(OUT, sub); os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name), dpi=300, bbox_inches='tight'); plt.close(fig)
    print(f'  saved {os.path.join(sub, name)}')


# ══════════════════════════════════════════════════════════════════════════════
# 2. DATA
# ══════════════════════════════════════════════════════════════════════════════
def find_csv():
    if DATA_PATH and os.path.exists(DATA_PATH):
        return DATA_PATH
    cands = ['Epileptic Seizure Recognition.csv', 'data.csv', './data/data.csv',
             '/kaggle/input/epileptic-seizure-recognition/Epileptic Seizure Recognition.csv',
             '/kaggle/input/datasets/yasserhessein/epileptic-seizure-recognition/Epileptic Seizure Recognition.csv',
             '/kaggle/input/datasets/harunshimanto/epileptic-seizure-recognition/Epileptic Seizure Recognition.csv']
    for p in cands:
        if os.path.exists(p):
            return p
    raise FileNotFoundError('Set DATA_PATH to the Epileptic Seizure Recognition CSV.')


def load_raw():
    p = find_csv(); df = pd.read_csv(p)
    print(f'Loaded {p}  shape={df.shape}')
    ids = df.iloc[:, 0].astype(str)
    m = ids.str.extract(r'^X(\d+)\.(.+)$')
    if m.isna().any().any():
        raise ValueError('Unexpected row-ID format; expected "X{chunk}.{recording}".')
    chunk = m[0].astype(int).values
    rec = m[1].values
    y_orig = df['y'].values.astype(int)
    X = df[[f'X{i}' for i in range(1, N_TIME + 1)]].values.astype(np.float32)
    # sanity check: 23 chunks per recording, one label per recording
    g = pd.DataFrame({'rec': rec, 'y': y_orig}).groupby('rec')
    assert (g.size() == 23).all() and (g['y'].nunique() == 1).all(), 'recording grouping check failed'
    print(f'  {len(set(rec))} recordings x 23 chunks; recordings per label:',
          dict(pd.Series(y_orig).groupby(y_orig).size() // 23))
    return X, y_orig, rec, chunk


def normalise(X):
    """Per-segment 5–95th percentile scaling to [-1, 1] (as in the original code)."""
    mn = np.percentile(X, 5, axis=-1, keepdims=True)
    mx = np.percentile(X, 95, axis=-1, keepdims=True)
    return (np.clip((X - mn) / (mx - mn + 1e-8), 0, 1) * 2 - 1).astype(np.float32)


def select_classes(X, y_orig, rec, chunk, ns_labels, ns_subsample=False, seed=SEED):
    """Map to 3 classes. ns_labels = Kaggle labels used as Non-Seizure."""
    keep = np.isin(y_orig, [1, 2] + list(ns_labels))
    X, y_orig, rec, chunk = X[keep], y_orig[keep], rec[keep], chunk[keep]
    y = np.where(y_orig == 1, 2, np.where(y_orig == 2, 1, 0)).astype(np.int32)
    if ns_subsample:                         # original protocol: random 2,300 NS rows
        rng = np.random.RandomState(seed)
        ns = np.where(y == 0)[0]
        drop = np.setdiff1d(ns, rng.choice(ns, (y == 1).sum(), replace=False))
        k = np.setdiff1d(np.arange(len(y)), drop)
        X, y, rec, chunk = X[k], y[k], rec[k], chunk[k]
    print(f'  classes: ' + ', '.join(f'{n}={(y == i).sum()}' for i, n in enumerate(CLASS_NAMES)))
    return normalise(X)[:, None, :], y, rec, chunk


def split_data(y, rec, mode='recording', seed=SEED, frac=(0.70, 0.15, 0.15)):
    """Return index arrays (train, val, test). mode='recording' keeps all chunks of a
    recording in one partition (stratified by class); mode='segment' = old split."""
    rng = np.random.RandomState(seed)
    tr, va, te = [], [], []
    for c in [0, 1, 2]:
        if mode == 'recording':
            units = np.unique(rec[y == c]); rng.shuffle(units)
            n = len(units); a = int(round(frac[0] * n)); b = a + int(round(frac[1] * n))
            for lst, us in ((tr, units[:a]), (va, units[a:b]), (te, units[b:])):
                lst.extend(np.where((y == c) & np.isin(rec, us))[0])
        else:
            idx = np.where(y == c)[0]; rng.shuffle(idx)
            n = len(idx); a = int(round(frac[0] * n)); b = a + int(round(frac[1] * n))
            tr.extend(idx[:a]); va.extend(idx[a:b]); te.extend(idx[b:])
    tr, va, te = (np.array(sorted(v)) for v in (tr, va, te))
    tr = rng.permutation(tr)
    for nm, ii in (('train', tr), ('val', va), ('test', te)):
        print(f'  {nm:5s}: {len(ii):5d} segments, {len(np.unique(rec[ii])):3d} recordings | ' +
              ' '.join(f'{CLASS_NAMES[c]}={np.sum(y[ii] == c)}' for c in range(3)))
    if mode == 'recording':
        assert not (set(rec[tr]) & set(rec[te])) and not (set(rec[tr]) & set(rec[va]))
    return tr, va, te


# ══════════════════════════════════════════════════════════════════════════════
# 3. DWT DENOISING (vectorised)
# ══════════════════════════════════════════════════════════════════════════════
def dwt_denoise(X):
    """db4, level 4, universal soft threshold per segment. X: (N,1,T)."""
    x = X[:, 0, :].astype(np.float64)
    cs = pywt.wavedec(x, DWT_WAVELET, level=DWT_LEVEL, axis=-1)
    sigma = np.median(np.abs(cs[-1]), axis=-1) / 0.6745
    th = (sigma * np.sqrt(2 * np.log(x.shape[-1])))[:, None]
    cs = [cs[0]] + [np.sign(c) * np.maximum(np.abs(c) - th, 0) for c in cs[1:]]
    den = pywt.waverec(cs, DWT_WAVELET, axis=-1)[:, :x.shape[-1]]
    den = np.where(np.isfinite(den), den, x)
    resid = x - den
    snr = 10 * np.log10(den.var(-1) / (resid.var(-1) + 1e-12) + 1e-12)
    st = {'snr_db_mean': float(np.mean(snr)), 'snr_db_std': float(np.std(snr))}
    return np.clip(den, -3, 3).astype(np.float32)[:, None, :], st


# ══════════════════════════════════════════════════════════════════════════════
# 4. FEATURES (vectorised)
# ══════════════════════════════════════════════════════════════════════════════
def band_powers(X):
    f, P = welch(X[:, 0, :].astype(np.float64), fs=FS, nperseg=WELCH_NPERSEG, axis=-1)
    out = np.zeros((len(X), len(BANDS)), dtype=np.float32)
    for j, (lo, hi) in enumerate(BANDS.values()):
        m = (f >= lo) & (f < hi)
        out[:, j] = P[:, m].sum(-1) * (f[1] - f[0])     # rectangle rule: same units for every band
    return out


class PSDScaler:
    """Standardise PSD with statistics from the training set only."""
    def fit(self, P):
        self.mu = P.mean(0, keepdims=True); self.sd = P.std(0, keepdims=True) + 1e-8; return self
    def transform(self, P):
        return np.clip((P - self.mu) / self.sd, -5, 5).astype(np.float32)


def stft_mag(X):
    _, _, Z = scipy_stft(X[:, 0, :].astype(np.float64), fs=FS, nperseg=STFT_NPERSEG,
                         noverlap=STFT_NOVERLAP, axis=-1)
    Z = np.abs(Z).astype(np.float32)             # (N, 17, 24)
    m = Z.max(axis=(1, 2), keepdims=True)
    return Z / np.where(m == 0, 1, m)


def prep_inputs(X, psd):
    x2d = np.nan_to_num(X[..., None].astype(np.float32))           # (N,1,T,1)
    raw = np.nan_to_num(X.transpose(0, 2, 1).astype(np.float32))   # (N,T,1)
    return [x2d, raw, psd]


# ══════════════════════════════════════════════════════════════════════════════
# 5. GAN AUGMENTATION + QUALITY METRICS
# ══════════════════════════════════════════════════════════════════════════════
def train_gan(Xcls, epochs=GAN_EPOCHS, batch_size=32, latent_dim=GAN_LATENT):
    Xf = np.clip(Xcls[:, 0, :], -1, 1).astype(np.float32); T = Xf.shape[1]
    G = tf.keras.Sequential([layers.Input((latent_dim,)), layers.Dense(128, activation='relu'),
                             layers.BatchNormalization(), layers.Dense(256, activation='relu'),
                             layers.BatchNormalization(), layers.Dense(T, activation='tanh')])
    D = tf.keras.Sequential([layers.Input((T,)), layers.Dense(128), layers.LeakyReLU(0.2),
                             layers.Dropout(0.3), layers.Dense(64), layers.LeakyReLU(0.2),
                             layers.Dropout(0.3), layers.Dense(1, activation='sigmoid')])
    go, do = optimizers.Adam(1e-4, beta_1=0.5), optimizers.Adam(1e-4, beta_1=0.5)
    bce = tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05)

    @tf.function
    def step(real):
        n = tf.shape(real)[0]
        with tf.GradientTape() as dt:
            fk = G(tf.random.normal([n, latent_dim]), training=True)
            dr, df_ = D(real, training=True), D(fk, training=True)
            dl = bce(tf.ones_like(dr) * 0.9, dr) + bce(tf.zeros_like(df_) + 0.05, df_)
        g1, _ = tf.clip_by_global_norm(dt.gradient(dl, D.trainable_variables), 0.5)
        do.apply_gradients(zip(g1, D.trainable_variables))
        with tf.GradientTape() as gt:
            d2 = D(G(tf.random.normal([n, latent_dim]), training=True), training=True)
            gl = bce(tf.ones_like(d2), d2)
        g2, _ = tf.clip_by_global_norm(gt.gradient(gl, G.trainable_variables), 0.5)
        go.apply_gradients(zip(g2, G.trainable_variables))
        return dl, gl

    ds = tf.data.Dataset.from_tensor_slices(Xf).shuffle(2000, seed=SEED).batch(batch_size)
    hist = []
    for ep in range(epochs):
        for b in ds:
            dl, gl = step(b)
        hist.append((float(dl), float(gl)))
        if (ep + 1) % 100 == 0 or ep == epochs - 1:
            print(f'    GAN ep{ep + 1}: D={float(dl):.3f} G={float(gl):.3f}')
    return G, hist


def mmd_rbf(A, B, n=500, seed=SEED):
    rng = np.random.RandomState(seed)
    A = A[rng.choice(len(A), min(n, len(A)), replace=False)].astype(np.float64)
    B = B[rng.choice(len(B), min(n, len(B)), replace=False)].astype(np.float64)
    Z = np.vstack([A, B]); sq = (Z ** 2).sum(1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0)
    gamma = 1.0 / (np.median(D2[D2 > 0]) + 1e-12)
    K = np.exp(-gamma * D2); na = len(A)
    Kaa, Kbb, Kab = K[:na, :na], K[na:, na:], K[:na, na:]
    m = len(B)
    return float((Kaa.sum() - np.trace(Kaa)) / (na * (na - 1)) +
                 (Kbb.sum() - np.trace(Kbb)) / (m * (m - 1)) - 2 * Kab.mean())


def acf_mean(X, maxlag=50):
    x = X - X.mean(1, keepdims=True)
    v = (x ** 2).sum(1) + 1e-12
    return np.array([((x[:, :-k] * x[:, k:]).sum(1) / v).mean() for k in range(1, maxlag + 1)])


def gan_quality(real, synth):
    bp_r = band_powers(real[:, None, :]).mean(0); bp_s = band_powers(synth[:, None, :]).mean(0)
    psd_sim = 100 * (1 - np.mean(np.abs(bp_r - bp_s) / (bp_r + 1e-12)))
    acf_sim = float(np.corrcoef(acf_mean(real), acf_mean(synth))[0, 1])
    return {'MMD': mmd_rbf(real, synth), 'PSD_similarity_pct': float(psd_sim), 'ACF_similarity': acf_sim}


def gan_augment(Xtr, ytr, tag):
    """Double every class with a class-wise GAN trained on the TRAINING split only."""
    print('\n── GAN augmentation (2x per class, training split only)')
    Xs, ys, qual, ghist = [Xtr], [ytr], {}, {}
    for c in [0, 1, 2]:
        Xc = Xtr[ytr == c]
        print(f'  {CLASS_NAMES[c]}: {len(Xc)} -> {2 * len(Xc)}')
        G, h = train_gan(Xc)
        syn = np.clip(G.predict(np.random.randn(len(Xc), GAN_LATENT).astype(np.float32),
                                verbose=0, batch_size=1024), -1, 1).astype(np.float32)
        qual[CLASS_NAMES[c]] = gan_quality(Xc[:, 0, :], syn); ghist[CLASS_NAMES[c]] = h
        print('    quality:', {k: round(v, 4) for k, v in qual[CLASS_NAMES[c]].items()})
        Xs.append(syn[:, None, :]); ys.append(np.full(len(Xc), c, np.int32))
        tf.keras.backend.clear_session()
    Xa, ya = np.concatenate(Xs), np.concatenate(ys)
    is_syn = np.r_[np.zeros(len(Xtr), bool), np.ones(len(Xa) - len(Xtr), bool)]
    p = np.random.permutation(len(Xa))
    pd.DataFrame(qual).T.to_csv(os.path.join(OUT, tag, 'gan_quality.csv'))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for i, (k, h) in enumerate(ghist.items()):
        h = np.array(h); ax[i].plot(h[:, 0], label='D loss'); ax[i].plot(h[:, 1], label='G loss')
        ax[i].set_title(f'GAN — {k}'); ax[i].set_xlabel('Epoch'); ax[i].legend()
    sv(fig, 'gan_losses.png', tag)
    return Xa[p], ya[p], is_syn[p], qual


# ══════════════════════════════════════════════════════════════════════════════
# 6. MODELS
# ══════════════════════════════════════════════════════════════════════════════
def build_main_model(n_time=N_TIME, psd_dim=len(BANDS), F1=16, D=2, F2=32, dropout=0.5):
    """EEGNet_PSD_v3: EEGNet branch + Conv1D/BiLSTM branch + PSD branch (as in the paper run)."""
    inp_eeg = layers.Input((1, n_time, 1), name='eeg')
    a = layers.Conv2D(F1, (1, 32), padding='same', use_bias=False)(inp_eeg)
    a = layers.BatchNormalization()(a)
    a = layers.DepthwiseConv2D((1, 1), use_bias=False, depth_multiplier=D,
                               depthwise_constraint=tf.keras.constraints.MaxNorm(1.))(a)
    a = layers.BatchNormalization()(a); a = layers.Activation('elu')(a)
    a = layers.AveragePooling2D((1, 4))(a); a = layers.Dropout(dropout)(a)
    a = layers.SeparableConv2D(F2, (1, 8), padding='same', use_bias=False)(a)
    a = layers.BatchNormalization()(a); a = layers.Activation('elu')(a)
    a = layers.AveragePooling2D((1, 4))(a); a = layers.Dropout(dropout)(a)
    a = layers.SeparableConv2D(F2 * 2, (1, 4), padding='same', use_bias=False)(a)
    a = layers.BatchNormalization()(a); a = layers.Activation('elu')(a)
    a = layers.Dropout(dropout)(a); a = layers.Flatten()(a)

    inp_raw = layers.Input((n_time, 1), name='raw')
    r = layers.Conv1D(32, 7, padding='same', activation='elu')(inp_raw)
    r = layers.BatchNormalization()(r); r = layers.MaxPooling1D(2)(r)
    r = layers.Conv1D(64, 5, padding='same', activation='elu')(r)
    r = layers.BatchNormalization()(r); r = layers.MaxPooling1D(2)(r)
    r = layers.Conv1D(128, 3, padding='same', activation='elu')(r)
    r = layers.BatchNormalization()(r)
    r = layers.Bidirectional(layers.LSTM(64, dropout=0.3))(r)
    r = layers.Dropout(0.4)(r)

    inp_psd = layers.Input((psd_dim,), name='psd')
    b = layers.LayerNormalization()(inp_psd)
    b = layers.Dense(128, activation='elu', kernel_regularizer=regularizers.l2(1e-4))(b)
    b = layers.BatchNormalization()(b); b = layers.Dropout(0.3)(b)
    b = layers.Dense(64, activation='elu', kernel_regularizer=regularizers.l2(1e-4))(b)
    b = layers.Dropout(0.3)(b)
    b = layers.Dense(32, activation='elu', kernel_regularizer=regularizers.l2(1e-4))(b)
    b = layers.Dropout(0.2)(b)

    x = layers.Concatenate()([a, r, b])
    x = layers.Dense(256, activation='elu', kernel_constraint=tf.keras.constraints.MaxNorm(1.))(x)
    x = layers.BatchNormalization()(x); x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='elu', kernel_constraint=tf.keras.constraints.MaxNorm(0.5))(x)
    x = layers.BatchNormalization()(x); x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='elu', kernel_constraint=tf.keras.constraints.MaxNorm(0.25))(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(3, activation='softmax', kernel_constraint=tf.keras.constraints.MaxNorm(0.25),
                       name='output')(x)
    return Model([inp_eeg, inp_raw, inp_psd], out, name='EEGNet_PSD_v3')


def build_light_model(n_time=N_TIME, psd_dim=len(BANDS)):
    """Lighter 3-branch model used for CV and ablation (same as the original analysis cell)."""
    inp_eeg = layers.Input((1, n_time, 1), name='eeg')
    a = layers.Conv2D(16, (1, 32), padding='same', use_bias=False)(inp_eeg)
    a = layers.BatchNormalization()(a)
    a = layers.DepthwiseConv2D((1, 1), use_bias=False, depth_multiplier=2,
                               depthwise_constraint=tf.keras.constraints.MaxNorm(1.))(a)
    a = layers.BatchNormalization()(a); a = layers.Activation('elu')(a)
    a = layers.AveragePooling2D((1, 4))(a); a = layers.Dropout(0.5)(a)
    a = layers.SeparableConv2D(32, (1, 8), padding='same', use_bias=False)(a)
    a = layers.BatchNormalization()(a); a = layers.Activation('elu')(a)
    a = layers.AveragePooling2D((1, 4))(a); a = layers.Dropout(0.5)(a); a = layers.Flatten()(a)
    inp_raw = layers.Input((n_time, 1), name='raw')
    r = layers.Conv1D(32, 7, padding='same', activation='elu')(inp_raw)
    r = layers.BatchNormalization()(r); r = layers.MaxPooling1D(4)(r)
    r = layers.Conv1D(64, 5, padding='same', activation='elu')(r)
    r = layers.BatchNormalization()(r); r = layers.GlobalAveragePooling1D()(r); r = layers.Dropout(0.4)(r)
    inp_psd = layers.Input((psd_dim,), name='psd')
    b = layers.LayerNormalization()(inp_psd)
    b = layers.Dense(64, activation='elu')(b); b = layers.Dropout(0.3)(b)
    b = layers.Dense(32, activation='elu')(b); b = layers.Dropout(0.3)(b)
    x = layers.Concatenate()([a, r, b])
    x = layers.Dense(128, activation='elu')(x); x = layers.BatchNormalization()(x); x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='elu')(x); x = layers.Dropout(0.3)(x)
    out = layers.Dense(3, activation='softmax')(x)
    m = Model([inp_eeg, inp_raw, inp_psd], out)
    m.compile(optimizer=optimizers.Adam(5e-4),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
              metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return m


def train_main_model(Xtr_in, ytr, Xva_in, yva, tag):
    set_seed()
    model = build_main_model(psd_dim=Xtr_in[2].shape[1])
    steps = max(1, len(ytr) // BATCH) * EPOCHS
    lr = tf.keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=steps, alpha=1e-6)
    model.compile(optimizer=optimizers.Adam(lr),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc'),
                           tf.keras.metrics.Recall(name='recall')])
    print(f'  params: {model.count_params():,} | train segments: {len(ytr):,}')
    cb = [callbacks.TerminateOnNaN(),
          callbacks.EarlyStopping('val_auc', patience=PATIENCE, mode='max', min_delta=1e-4,
                                  restore_best_weights=True, verbose=1),
          callbacks.ModelCheckpoint(os.path.join(OUT, tag, 'best_model.keras'), monitor='val_auc',
                                    mode='max', save_best_only=True)]
    t0 = time.time()
    h = model.fit(Xtr_in, to_categorical(ytr, 3), validation_data=(Xva_in, to_categorical(yva, 3)),
                  epochs=EPOCHS, batch_size=BATCH, callbacks=cb, verbose=2)
    print(f'  training time: {(time.time() - t0) / 60:.1f} min')
    hist = h.history
    best = int(np.argmax(hist['val_auc'])) + 1
    pd.DataFrame(hist).to_csv(os.path.join(OUT, tag, 'training_history.csv'), index_label='epoch')
    return model, hist, best


# ══════════════════════════════════════════════════════════════════════════════
# 7. METRICS, THRESHOLD, BOOTSTRAP, PREVALENCE
# ══════════════════════════════════════════════════════════════════════════════
def apply_threshold(probs, t):
    yp = np.argmax(probs, 1).copy()
    if t is not None:
        yp[probs[:, 1] >= t] = 1
    return yp


def tune_threshold(probs_val, yval):
    best_f, best_t = -1, None
    for t in np.round(np.arange(0.10, 0.651, 0.01), 2):
        f = f1_score(yval, apply_threshold(probs_val, t), average='macro', zero_division=0)
        if f > best_f:
            best_f, best_t = f, float(t)
    f_arg = f1_score(yval, np.argmax(probs_val, 1), average='macro', zero_division=0)
    if f_arg >= best_f:                       # threshold must beat plain argmax on validation
        return None, f_arg
    return best_t, best_f


def compute_metrics(y, yp, probs):
    cm = confusion_matrix(y, yp, labels=[0, 1, 2])
    per = {}
    for i, n in enumerate(CLASS_NAMES):
        tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp; tn = cm.sum() - tp - fn - fp
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
        per[n] = {'precision': 100 * prec, 'recall': 100 * rec,
                  'f1': 100 * (2 * prec * rec / (prec + rec) if prec + rec else 0.0),
                  'specificity': 100 * tn / (tn + fp), 'support': int(cm[i].sum()),
                  'auc': 100 * roc_auc_score((y == i).astype(int), probs[:, i])}
    yb = to_categorical(y, 3)
    m = {'accuracy': 100 * accuracy_score(y, yp),
         'precision': 100 * precision_score(y, yp, average='macro', zero_division=0),
         'recall': 100 * recall_score(y, yp, average='macro', zero_division=0),
         'f1': 100 * f1_score(y, yp, average='macro', zero_division=0),
         'specificity': float(np.mean([per[n]['specificity'] for n in CLASS_NAMES])),
         'auc_macro_ovr': 100 * roc_auc_score(yb, probs, multi_class='ovr', average='macro'),
         'brier': float(np.mean([brier_score_loss(yb[:, i], probs[:, i]) for i in range(3)])),
         'log_loss': float(log_loss(y, probs, labels=[0, 1, 2])),
         'n_correct': int((yp == y).sum()), 'n_wrong': int((yp != y).sum())}
    return m, per, cm


def cluster_bootstrap(y, yp, probs, groups, n_boot=N_BOOT, seed=SEED):
    """Resample RECORDINGS (stratified by class) with replacement; point estimate = full test set."""
    rng = np.random.RandomState(seed)
    by_cls = {c: np.unique(groups[y == c]) for c in [0, 1, 2]}
    idx_of = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    keys = ['accuracy', 'precision', 'recall', 'f1', 'auc_macro_ovr']
    res = {k: [] for k in keys}
    for _ in range(n_boot):
        gs = np.concatenate([rng.choice(by_cls[c], len(by_cls[c]), replace=True) for c in [0, 1, 2]])
        ii = np.concatenate([idx_of[g] for g in gs])
        m, _, _ = compute_metrics(y[ii], yp[ii], probs[ii])
        for k in keys:
            res[k].append(m[k])
    full, _, _ = compute_metrics(y, yp, probs)
    return {k: {'point': full[k], 'lo': float(np.percentile(v, 2.5)), 'hi': float(np.percentile(v, 97.5))}
            for k, v in res.items()}


def prevalence_adjusted(cm, prev):
    R = cm / cm.sum(1, keepdims=True)
    J = R * np.asarray(prev)[:, None]
    pp = J.sum(0)
    return {'prevalence': list(prev), 'expected_accuracy': 100 * float(np.trace(J)),
            'ppv': {n: (100 * float(J[i, i] / pp[i]) if pp[i] > 0 else None) for i, n in enumerate(CLASS_NAMES)},
            'fraction_predicted': {n: 100 * float(pp[i]) for i, n in enumerate(CLASS_NAMES)}}


# ══════════════════════════════════════════════════════════════════════════════
# 8. FIGURES
# ══════════════════════════════════════════════════════════════════════════════
def fig_dwt_example(Xraw, Xden, y, st, tag):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    t = np.arange(N_TIME) / FS
    for c in range(3):
        i = np.where(y == c)[0][0]
        ax[c].plot(t, Xraw[i, 0], color='#EF5350', alpha=0.7, lw=1.2, label='Normalised raw')
        ax[c].plot(t, Xden[i, 0], color='#1565C0', lw=1.6, label='DWT denoised')
        ax[c].set_title(CLASS_NAMES[c]); ax[c].set_xlabel('Time (s)')
    ax[0].set_ylabel('Amplitude (a.u.)'); ax[0].legend(fontsize=9)
    fig.suptitle(f"DWT denoising (db4, level {DWT_LEVEL}) — denoised-to-residual power ratio "
                 f"{st['snr_db_mean']:.2f} ± {st['snr_db_std']:.2f} dB", fontweight='bold')
    sv(fig, 'dwt_examples.png', tag)


def fig_stft_psd(X, psd_raw, y, tag):
    S = stft_mag(X[[np.where(y == c)[0][0] for c in range(3)]])
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
    for c in range(3):
        ax[c].imshow(S[c], aspect='auto', origin='lower', cmap='viridis',
                     extent=[0, SEG_SEC, 0, FS / 2])
        ax[c].set_title(f'STFT: {CLASS_NAMES[c]}'); ax[c].set_xlabel('Time (s)')
    ax[0].set_ylabel('Frequency (Hz)')
    lp = np.log10(psd_raw + 1e-12)
    for c in range(3):
        ax[3].bar(np.arange(len(BANDS)) + c * 0.27, lp[y == c].mean(0), 0.26,
                  color=C_LIST[c], label=CLASS_NAMES[c])
    ax[3].set_xticks(np.arange(len(BANDS)) + 0.27)
    ax[3].set_xticklabels([f'{k}\n{v[0]}-{v[1]} Hz' for k, v in BANDS.items()], fontsize=8)
    ax[3].set_ylabel('log10 band power (normalised signal)'); ax[3].legend(fontsize=8)
    ax[3].set_title('Mean band power (training set)')
    sv(fig, 'stft_psd.png', tag)


def fig_training(h, best, tag):
    ep = np.arange(1, len(h['loss']) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    ax[0].plot(ep, h['loss'], label='Train'); ax[0].plot(ep, h['val_loss'], '--', label='Val')
    ax[1].plot(ep, np.array(h['accuracy']) * 100, label='Train acc')
    ax[1].plot(ep, np.array(h['val_accuracy']) * 100, '--', label='Val acc')
    ax[1].plot(ep, np.array(h['val_auc']) * 100, ':', label='Val AUC')
    ax[2].plot(ep, np.array(h['val_recall']) * 100, label='Val recall')
    for a, t in zip(ax, ['Loss', 'Accuracy & AUC (%)', 'Validation recall (%)']):
        a.axvline(best, color='green', ls=':', label=f'Best epoch {best}'); a.set_title(t)
        a.set_xlabel('Epoch'); a.legend(fontsize=8)
    sv(fig, 'training_curves.png', tag)


def fig_cm(cm, m, tag):
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for a, d, f, t in zip(ax, [cm, cmn], ['d', '.2%'], ['Counts', 'Row-normalised']):
        sns.heatmap(d, annot=True, fmt=f, ax=a, cmap='Blues', xticklabels=CLASS_NAMES,
                    yticklabels=CLASS_NAMES, annot_kws={'size': 12, 'weight': 'bold'})
        a.set_xlabel('Predicted'); a.set_ylabel('True'); a.set_title(t)
    fig.suptitle(f"Test set — accuracy {m['accuracy']:.2f}%, macro-F1 {m['f1']:.2f}%", fontweight='bold')
    sv(fig, 'confusion_matrix.png', tag)


def fig_roc(y, probs, tag):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for i in range(3):
        yi = (y == i).astype(int)
        fpr, tpr, _ = roc_curve(yi, probs[:, i]); p, r, _ = precision_recall_curve(yi, probs[:, i])
        ax[0].plot(fpr, tpr, color=C_LIST[i], label=f'{CLASS_NAMES[i]} AUC={roc_auc_score(yi, probs[:, i]):.3f}')
        ax[1].plot(r, p, color=C_LIST[i], label=f'{CLASS_NAMES[i]} AP={average_precision_score(yi, probs[:, i]):.3f}')
    ax[0].plot([0, 1], [0, 1], 'k--', lw=1)
    ax[0].set(xlabel='FPR', ylabel='TPR', title='ROC (one-vs-rest)')
    ax[1].set(xlabel='Recall', ylabel='Precision', title='Precision-recall')
    ax[0].legend(); ax[1].legend()
    sv(fig, 'roc_pr.png', tag)


def fig_bootstrap(bs, tag):
    names = list(bs.keys())
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, k in enumerate(names):
        v = bs[k]
        ax.barh(i, v['point'], color='#90CAF9', height=0.55)
        ax.errorbar(v['point'], i, xerr=[[v['point'] - v['lo']], [v['hi'] - v['point']]],
                    fmt='none', color='k', capsize=6, lw=2)
        ax.text(v['hi'] + 0.4, i, f"{v['point']:.2f} [{v['lo']:.2f}–{v['hi']:.2f}]", va='center', fontsize=9)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    lo = min(v['lo'] for v in bs.values())
    ax.set_xlim(max(0, lo - 5), 108); ax.set_xlabel('Score (%)')
    ax.set_title(f'Test metrics with 95% cluster-bootstrap CI ({N_BOOT} resamples of recordings)')
    sv(fig, 'bootstrap_ci.png', tag)


def fig_error_calibration(y, yp, probs, tag, n_bins=10):
    conf = probs.max(1); ok = yp == y
    yb = to_categorical(y, 3)
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.5))
    ax[0].hist(conf[ok], 25, alpha=.7, density=True, color='#2E7D32', label=f'Correct n={ok.sum()}')
    ax[0].hist(conf[~ok], 25, alpha=.7, density=True, color='#D32F2F', label=f'Wrong n={(~ok).sum()}')
    ax[0].set_title('Confidence'); ax[0].legend()
    for i in range(3):
        ax[1].hist(conf[y == i], 20, alpha=.6, density=True, color=C_LIST[i], label=CLASS_NAMES[i])
    ax[1].set_title('Confidence by true class'); ax[1].legend(fontsize=8)
    ax[2].plot([0, 1], [0, 1], 'k--')
    ece, mce = [], []
    bins = np.linspace(0, 1, n_bins + 1)
    for i in range(3):
        fop, mpv = calibration_curve(yb[:, i], probs[:, i], n_bins=n_bins)
        ax[2].plot(mpv, fop, 'o-', color=C_LIST[i], label=CLASS_NAMES[i])
        e = mx = 0
        for lo, hi in zip(bins[:-1], bins[1:]):
            mk = (probs[:, i] >= lo) & ((probs[:, i] < hi) if hi < 1 else (probs[:, i] <= hi))
            if mk.any():
                g = abs(yb[mk, i].mean() - probs[mk, i].mean()); e += mk.mean() * g; mx = max(mx, g)
        ece.append(e); mce.append(mx)
    ax[2].set(title='Reliability diagram', xlabel='Mean predicted probability', ylabel='Fraction positive')
    ax[2].legend(fontsize=8)
    x = np.arange(3)
    ax[3].bar(x - .18, ece, .35, label='ECE'); ax[3].bar(x + .18, mce, .35, label='MCE')
    ax[3].set_xticks(x); ax[3].set_xticklabels(CLASS_NAMES, fontsize=9); ax[3].legend()
    ax[3].set_title('Calibration error per class')
    sv(fig, 'error_calibration.png', tag)
    return {CLASS_NAMES[i]: {'ECE': float(ece[i]), 'MCE': float(mce[i])} for i in range(3)}


# ══════════════════════════════════════════════════════════════════════════════
# 9. ONE EXPERIMENT
# ══════════════════════════════════════════════════════════════════════════════
EXP_CFG = {
    'main':            dict(ns_labels=[5],       split='recording', gan=True,  ns_subsample=False),
    'no_gan':          dict(ns_labels=[5],       split='recording', gan=False, ns_subsample=False),
    'within_modality': dict(ns_labels=[3],       split='recording', gan=True,  ns_subsample=False),
    'segment_split':   dict(ns_labels=[5],       split='segment',   gan=True,  ns_subsample=False),
    'original':        dict(ns_labels=[3, 4, 5], split='segment',   gan=True,  ns_subsample=True),
}


def run_experiment(tag, RAW):
    cfg = EXP_CFG[tag]; set_seed()
    os.makedirs(os.path.join(OUT, tag), exist_ok=True)
    print('\n' + '=' * 78 + f'\n EXPERIMENT: {tag}   {cfg}\n' + '=' * 78)
    X, y, rec, chunk = select_classes(*RAW, ns_labels=cfg['ns_labels'], ns_subsample=cfg['ns_subsample'])
    tr, va, te = split_data(y, rec, cfg['split'])

    Xd, dst = dwt_denoise(X)                     # per-segment operation -> no leakage
    print(f"  DWT: denoised-to-residual power ratio {dst['snr_db_mean']:.2f} ± {dst['snr_db_std']:.2f} dB")
    fig_dwt_example(X[te], Xd[te], y[te], dst, tag)

    Xtr, ytr = Xd[tr], y[tr]; is_syn = np.zeros(len(tr), bool); gq = None
    if cfg['gan']:
        Xtr, ytr, is_syn, gq = gan_augment(Xtr, ytr, tag)

    scaler = PSDScaler().fit(band_powers(Xtr))
    P_tr, P_va, P_te = (scaler.transform(band_powers(A)) for A in (Xtr, Xd[va], Xd[te]))
    fig_stft_psd(Xd[tr], band_powers(Xd[tr]), y[tr], tag)

    print('\n── Training main model')
    model, hist, best = train_main_model(prep_inputs(Xtr, P_tr), ytr, prep_inputs(Xd[va], P_va), y[va], tag)
    fig_training(hist, best, tag)

    p_va = model.predict(prep_inputs(Xd[va], P_va), verbose=0, batch_size=512)
    p_te = model.predict(prep_inputs(Xd[te], P_te), verbose=0, batch_size=512)
    p_tr_real = model.predict(prep_inputs(Xtr[~is_syn], P_tr[~is_syn]), verbose=0, batch_size=512)
    thr, f_val = tune_threshold(p_va, y[va])
    print(f'  Pre-Seizure threshold (tuned on validation): {thr}  (val macro-F1 {100 * f_val:.2f}%)')
    yp = apply_threshold(p_te, thr)

    m, per, cm = compute_metrics(y[te], yp, p_te)
    m_arg, _, _ = compute_metrics(y[te], np.argmax(p_te, 1), p_te)
    print(classification_report(y[te], yp, target_names=CLASS_NAMES, digits=4))
    print('  confusion matrix (rows true, cols predicted):\n', cm)
    bs = cluster_bootstrap(y[te], yp, p_te, rec[te])
    for k, v in bs.items():
        print(f"  {k:14s} {v['point']:6.2f}  95% CI [{v['lo']:.2f}, {v['hi']:.2f}]")
    train_acc_real = 100 * accuracy_score(ytr[~is_syn], np.argmax(p_tr_real, 1))
    val_m, _, _ = compute_metrics(y[va], apply_threshold(p_va, thr), p_va)

    fig_cm(cm, m, tag); fig_roc(y[te], p_te, tag); fig_bootstrap(bs, tag)
    cal = fig_error_calibration(y[te], yp, p_te, tag)

    # save predictions — every later analysis must use exactly these
    pred = pd.DataFrame({'recording': rec[te], 'chunk': chunk[te], 'y_true': y[te], 'y_pred': yp,
                         'p_nonseizure': p_te[:, 0], 'p_preseizure': p_te[:, 1], 'p_seizure': p_te[:, 2]})
    pred.to_csv(os.path.join(OUT, tag, 'test_predictions.csv'), index=False)
    pd.DataFrame({'recording': rec[va], 'chunk': chunk[va], 'y_true': y[va], 'p_nonseizure': p_va[:, 0],
                  'p_preseizure': p_va[:, 1], 'p_seizure': p_va[:, 2]}).to_csv(
        os.path.join(OUT, tag, 'val_predictions.csv'), index=False)

    res = {'experiment': tag, 'config': cfg,
           'n_segments': {'train_real': int(len(tr)), 'train_total': int(len(ytr)), 'val': int(len(va)), 'test': int(len(te))},
           'n_recordings_test_per_class': {CLASS_NAMES[c]: int(len(np.unique(rec[te][y[te] == c]))) for c in range(3)},
           'dwt': dst, 'gan_quality': gq, 'threshold_preseizure': thr,
           'best_epoch': best, 'epochs_run': len(hist['loss']),
           'train_accuracy_real_segments': train_acc_real,
           'val_metrics': val_m, 'test_metrics': m, 'test_metrics_argmax': m_arg,
           'per_class': per, 'confusion_matrix': cm.tolist(), 'bootstrap_ci': bs, 'calibration': cal,
           'prevalence_adjusted_90_9_1': prevalence_adjusted(cm, [0.90, 0.09, 0.01])}
    with open(os.path.join(OUT, tag, 'results.json'), 'w') as f:
        json.dump(res, f, indent=2, default=float)
    ctx = dict(X=X, Xd=Xd, y=y, rec=rec, chunk=chunk, tr=tr, va=va, te=te, Xtr=Xtr, ytr=ytr,
               is_syn=is_syn, scaler=scaler, P_tr=P_tr, P_va=P_va, P_te=P_te,
               p_va=p_va, p_te=p_te, yp=yp, model=model)
    return res, ctx


# ══════════════════════════════════════════════════════════════════════════════
# 10. CROSS-VALIDATION (grouped by recording) & ABLATION (real)
# ══════════════════════════════════════════════════════════════════════════════
def fit_light(Xtr, Ptr, ytr, Xva, Pva, yva, epochs, use_raw=True, use_psd=True):
    set_seed()
    def inp(X, P):
        x2d, raw, p = prep_inputs(X, P)
        if not use_raw: raw = np.zeros_like(raw)
        if not use_psd: p = np.zeros_like(p)
        return [x2d, raw, p]
    m = build_light_model(psd_dim=Ptr.shape[1])
    m.fit(inp(Xtr, Ptr), to_categorical(ytr, 3), validation_data=(inp(Xva, Pva), to_categorical(yva, 3)),
          epochs=epochs, batch_size=BATCH, verbose=0,
          callbacks=[callbacks.EarlyStopping('val_auc', patience=10, mode='max', restore_best_weights=True)])
    return m, inp


def run_cv(ctx, tag, n_splits=5):
    print('\n── 5-fold cross-validation (StratifiedGroupKFold by recording, light model)')
    X, Xd, y, rec = ctx['X'], ctx['Xd'], ctx['y'], ctx['rec']
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    for k, (a, b) in enumerate(sgkf.split(Xd, y, groups=rec)):
        assert not set(rec[a]) & set(rec[b])
        # inner validation split for early stopping (by recording)
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        ia, ib = next(inner.split(Xd[a], y[a], groups=rec[a]))
        trn, val = a[ia], a[ib]
        sc = PSDScaler().fit(band_powers(Xd[trn]))
        P = sc.transform(band_powers(Xd))
        m, inp = fit_light(Xd[trn], P[trn], y[trn], Xd[val], P[val], y[val], CV_EPOCHS)
        pr = m.predict(inp(Xd[b], P[b]), verbose=0, batch_size=512)
        mm, _, _ = compute_metrics(y[b], np.argmax(pr, 1), pr)
        rows.append({'fold': k + 1, **{kk: mm[kk] for kk in ['accuracy', 'precision', 'recall', 'f1', 'auc_macro_ovr']}})
        print(f"  fold {k + 1}: acc {mm['accuracy']:.2f}  F1 {mm['f1']:.2f}  AUC {mm['auc_macro_ovr']:.2f}")
        tf.keras.backend.clear_session()
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, tag, 'cv_results.csv'), index=False)
    print(df.describe().loc[['mean', 'std']].round(2))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for c in ['accuracy', 'precision', 'recall', 'f1', 'auc_macro_ovr']:
        ax.plot(df['fold'], df[c], 'o-', label=f"{c} {df[c].mean():.1f}±{df[c].std():.1f}")
    ax.set(xlabel='Fold', ylabel='Score (%)', title='Grouped 5-fold CV (light model)'); ax.legend(fontsize=8)
    sv(fig, 'cv.png', tag)
    return df


def run_ablation(ctx, tag, main_metrics):
    print('\n── Ablation (light model; train=train split, early stop=val, evaluated on test)')
    X, Xd, y = ctx['X'], ctx['Xd'], ctx['y']; tr, va, te = ctx['tr'], ctx['va'], ctx['te']
    rows = []

    def run(name, Xsrc, use_psd, use_raw, Xtr_override=None, ytr_override=None):
        Xtr_ = Xsrc[tr] if Xtr_override is None else Xtr_override
        ytr_ = y[tr] if ytr_override is None else ytr_override
        sc = PSDScaler().fit(band_powers(Xtr_))
        Ptr, Pva, Pte = sc.transform(band_powers(Xtr_)), sc.transform(band_powers(Xsrc[va])), sc.transform(band_powers(Xsrc[te]))
        m, inp = fit_light(Xtr_, Ptr, ytr_, Xsrc[va], Pva, y[va], ABL_EPOCHS, use_raw=use_raw, use_psd=use_psd)
        pr = m.predict(inp(Xsrc[te], Pte), verbose=0, batch_size=512)
        mm, _, _ = compute_metrics(y[te], np.argmax(pr, 1), pr)
        rows.append({'variant': name, 'accuracy': mm['accuracy'], 'f1': mm['f1'], 'auc': mm['auc_macro_ovr']})
        print(f"  {name:38s} acc {mm['accuracy']:.2f}  F1 {mm['f1']:.2f}  AUC {mm['auc_macro_ovr']:.2f}")
        tf.keras.backend.clear_session()

    run('EEGNet branch only (raw input)', X, False, False)
    run('+ DWT', Xd, False, False)
    run('+ DWT + PSD branch', Xd, True, False)
    run('+ DWT + Conv1D branch', Xd, False, True)
    run('+ DWT + PSD + Conv1D (all branches)', Xd, True, True)
    if ctx['is_syn'].any():
        run('+ all branches + GAN data', Xd, True, True, Xtr_override=ctx['Xtr'], ytr_override=ctx['ytr'])
    rows.append({'variant': 'Full main model (EEGNet+BiLSTM+PSD, trained)', 'accuracy': main_metrics['accuracy'],
                 'f1': main_metrics['f1'], 'auc': main_metrics['auc_macro_ovr']})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, tag, 'ablation_results.csv'), index=False)
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(df)); w = 0.27
    for j, c in enumerate(['accuracy', 'f1', 'auc']):
        b = ax.bar(x + (j - 1) * w, df[c], w, label=c)
        for bb, v in zip(b, df[c]):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.3, f'{v:.1f}', ha='center', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(df['variant'], rotation=20, ha='right', fontsize=8)
    ax.set_ylim(max(0, df[['accuracy', 'f1', 'auc']].values.min() - 10), 102); ax.legend()
    ax.set_title('Ablation on the test split (measured, not simulated)')
    sv(fig, 'ablation.png', tag)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 11. EXPLORATORY DQN vs FIXED THRESHOLD
# ══════════════════════════════════════════════════════════════════════════════
# Sequences are built by concatenating, in chunk order, one non-seizure-type recording
# (Non-Seizure or Pre-Seizure) followed by one Seizure recording. The "onset" is the first
# Seizure chunk. This is an artificial construction (the benchmark has no real onsets).
# Latency = chunks from the first Seizure chunk to the first alert in the seizure part.
REWARD = {(0, 0): 2.0, (1, 1): 10.0, (0, 1): -15.0, (1, 0): -5.0}   # (action, is_seizure)


def build_sequences(df, seed=SEED):
    rng = np.random.RandomState(seed)
    get = lambda r: df[df.recording == r].sort_values('chunk')
    recs = {c: list(df[df.y_true == c].recording.unique()) for c in [0, 1, 2]}
    sz = recs[2][:]; rng.shuffle(sz)
    seqs = []
    for bg_c in [0, 1]:
        bg = recs[bg_c][:]; rng.shuffle(bg)
        for i, r in enumerate(bg):
            a, b = get(r), get(sz[i % len(sz)])
            P = np.vstack([a[['p_nonseizure', 'p_preseizure', 'p_seizure']].values,
                           b[['p_nonseizure', 'p_preseizure', 'p_seizure']].values]).astype(np.float32)
            lab = np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int)
            seqs.append((P, lab))
    return seqs


def run_policy(seqs, policy):
    """policy(P_t, prev_action) -> action. Returns per-sequence metrics."""
    tot_alert = tot_alert_sz = fa = bg_steps = 0; det = []; lat = []; reward = 0
    for P, lab in seqs:
        prev = 0; first = None
        for t in range(len(lab)):
            a = policy(P[t], prev); reward += REWARD[(a, lab[t])]
            if a == 1:
                tot_alert += 1
                if lab[t] == 1:
                    tot_alert_sz += 1
                    if first is None: first = t - int(np.argmax(lab))
                else:
                    fa += 1
            bg_steps += (lab[t] == 0); prev = a
        det.append(first is not None)
        if first is not None: lat.append(first)
    hours_bg = bg_steps * SEG_SEC / 3600
    return {'detection_rate_pct': 100 * np.mean(det),
            'mean_latency_chunks': float(np.mean(lat)) if lat else None,
            'mean_latency_s': float(np.mean(lat) * SEG_SEC) if lat else None,
            'false_alarms_per_hour': fa / hours_bg if hours_bg else None,
            'alert_precision_pct': 100 * tot_alert_sz / max(tot_alert, 1), 'total_reward': reward}


def train_dqn(seqs, episodes=DQN_EPISODES, gamma=0.95, seed=SEED):
    set_seed(seed)
    q = tf.keras.Sequential([layers.Input((4,)), layers.Dense(64, activation='relu'),
                             layers.Dense(64, activation='relu'), layers.Dense(2)])
    tgt = tf.keras.models.clone_model(q); tgt.set_weights(q.get_weights())
    opt = optimizers.Adam(1e-3)

    @tf.function
    def train_step(S, A, R, S2, D):
        qn = tf.reduce_max(tgt(S2), axis=1)
        y_ = R + gamma * qn * (1 - D)
        with tf.GradientTape() as tp:
            qv = tf.reduce_sum(q(S) * tf.one_hot(A, 2), axis=1)
            loss = tf.reduce_mean(tf.square(y_ - qv))
        opt.apply_gradients(zip(tp.gradient(loss, q.trainable_variables), q.trainable_variables))

    buf = collections.deque(maxlen=5000); eps = 1.0; step = 0; hist = []
    for ep in range(episodes):
        order = np.random.permutation(len(seqs)); ep_r = 0
        for si in order:
            P, lab = seqs[si]; prev = 0.0
            for t in range(len(lab)):
                s = np.r_[P[t], prev].astype(np.float32)
                a = np.random.randint(2) if np.random.rand() < eps else int(np.argmax(q(s[None]).numpy()))
                r = REWARD[(a, lab[t])]; ep_r += r
                done = float(t == len(lab) - 1)
                s2 = np.r_[P[min(t + 1, len(lab) - 1)], float(a)].astype(np.float32)
                buf.append((s, a, r, s2, done)); prev = float(a); step += 1
                if len(buf) >= 64 and step % 4 == 0:
                    bi = np.random.choice(len(buf), 64, replace=False)
                    S, A, R, S2, D = (np.array(z) for z in zip(*[buf[i] for i in bi]))
                    train_step(S.astype(np.float32), A.astype(np.int32), R.astype(np.float32),
                               S2.astype(np.float32), D.astype(np.float32))
                if step % 200 == 0:
                    tgt.set_weights(q.get_weights())
        eps = max(0.05, eps * 0.9)
        hist.append(ep_r)
    return q, hist


def run_dqn_analysis(tag):
    print('\n── Exploratory DQN vs fixed-threshold rule')
    val = pd.read_csv(os.path.join(OUT, tag, 'val_predictions.csv'))
    test = pd.read_csv(os.path.join(OUT, tag, 'test_predictions.csv'))
    s_val, s_te = build_sequences(val), build_sequences(test)
    print(f'  sequences: train(val split)={len(s_val)}  test={len(s_te)}')
    # fixed threshold: tune on validation sequences with the same reward
    best = max(((run_policy(s_val, lambda p, a, t=t: int(p[2] >= t))['total_reward'], t)
                for t in np.round(np.arange(0.05, 0.96, 0.05), 2)))
    tau = best[1]
    thr_res = run_policy(s_te, lambda p, a: int(p[2] >= tau))
    arg_res = run_policy(s_te, lambda p, a: int(np.argmax(p) == 2))
    q, hist = train_dqn(s_val)
    dqn_pol = lambda p, a: int(np.argmax(q(np.r_[p, a].astype(np.float32)[None]).numpy()))
    dqn_res = run_policy(s_te, dqn_pol)
    df = pd.DataFrame({'Fixed threshold (tau=%.2f, tuned on val)' % tau: thr_res,
                       'Argmax = Seizure': arg_res, 'DQN (%d episodes)' % len(hist): dqn_res}).T
    print(df.round(2)); df.to_csv(os.path.join(OUT, tag, 'dqn_vs_threshold.csv'))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(hist) + 1), hist, 'o-'); ax.set(xlabel='Episode', ylabel='Total reward',
                                                              title='DQN training reward (validation sequences)')
    sv(fig, 'dqn_training.png', tag)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 12. RUN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    RAW = load_raw()
    summary = []
    for tag in EXPERIMENTS:
        res, ctx = run_experiment(tag, RAW)
        m, bs = res['test_metrics'], res['bootstrap_ci']
        summary.append({'experiment': tag, 'NS_labels': str(EXP_CFG[tag]['ns_labels']),
                        'split': EXP_CFG[tag]['split'], 'GAN': EXP_CFG[tag]['gan'],
                        'accuracy': m['accuracy'], 'acc_CI': f"[{bs['accuracy']['lo']:.2f}, {bs['accuracy']['hi']:.2f}]",
                        'macro_F1': m['f1'], 'macro_AUC': m['auc_macro_ovr'],
                        'AUC_CI': f"[{bs['auc_macro_ovr']['lo']:.2f}, {bs['auc_macro_ovr']['hi']:.2f}]",
                        'specificity': m['specificity'], 'brier': m['brier'],
                        'recall_NS': res['per_class']['Non-Seizure']['recall'],
                        'recall_PreSz': res['per_class']['Pre-Seizure']['recall'],
                        'recall_Sz': res['per_class']['Seizure']['recall'],
                        'Sz_to_NS_missed': res['confusion_matrix'][2][0],
                        'threshold': res['threshold_preseizure'],
                        'train_acc_real': res['train_accuracy_real_segments'],
                        'val_acc': res['val_metrics']['accuracy']})
        if tag == 'main':
            if RUN_CV: run_cv(ctx, tag)
            if RUN_ABLATION: run_ablation(ctx, tag, m)
            if RUN_DQN: run_dqn_analysis(tag)
        tf.keras.backend.clear_session()
        pd.DataFrame(summary).to_csv(os.path.join(OUT, 'summary_all_experiments.csv'), index=False)
    print('\n' + '=' * 78 + '\nSUMMARY (test set)\n' + '=' * 78)
    print(pd.DataFrame(summary).round(2).to_string(index=False))
    print(f'\nTotal time {(time.time() - t0) / 60:.1f} min. Results in {os.path.abspath(OUT)}')


if __name__ == '__main__':
    main()
