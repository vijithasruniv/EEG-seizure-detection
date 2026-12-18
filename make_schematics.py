"""Draw Figure 1 (pipeline overview) and Figure 5 (layer-level architecture) of the manuscript.
Schematics only: no data are plotted. Run: python make_schematics.py  ->  figure1_pipeline.png, figure5_branches.png
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.size': 8, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
C_PRE, E_PRE = '#E8EEF6', '#4A6A93'
C_B1, E_B1 = '#E3F0E8', '#3E7D57'
C_B2, E_B2 = '#F4ECDF', '#9A6A2F'
C_B3, E_B3 = '#EDE7F3', '#6A4F8A'
C_FU, E_FU = '#F1F1F1', '#555555'
def box(ax, x, y, w, h, text, fc, ec, ls='-', fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.003,rounding_size=0.01',
                                fc=fc, ec=ec, lw=0.9, ls=ls, transform=ax.transAxes, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, transform=ax.transAxes, linespacing=1.15)
    return (x, y, w, h)
def arrow(ax, p, q, color='#333333', ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=0.8, color=color, ls=ls,
                                 transform=ax.transAxes, shrinkA=0, shrinkB=0, clip_on=False))
def line(ax, xs, ys): ax.plot(xs, ys, color='#333333', lw=0.8, transform=ax.transAxes, clip_on=False)
r = lambda b: (b[0] + b[2], b[1] + b[3] / 2); l = lambda b: (b[0], b[1] + b[3] / 2)
t = lambda b: (b[0] + b[2] / 2, b[1] + b[3]); btm = lambda b: (b[0] + b[2] / 2, b[1])

fig, ax = plt.subplots(figsize=(7.2, 4.3)); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
y0, h = 0.83, 0.13
b1 = box(ax, 0.005, y0, 0.215, h, 'Bonn benchmark\nSets A, D, E: 6,900\nsegments of 1.025 s', C_PRE, E_PRE)
b2 = box(ax, 0.255, y0, 0.215, h, 'Recording-level split\n70 / 15 / 15\n210 / 45 / 45 recordings', C_PRE, E_PRE)
b3 = box(ax, 0.505, y0, 0.215, h, 'Per-segment scaling\n5th–95th percentile\nto [−1, 1]', C_PRE, E_PRE)
b4 = box(ax, 0.755, y0, 0.24, h, 'DWT denoising\ndb4, 4 levels\nsoft threshold', C_PRE, E_PRE)
for a_, b_ in [(b1, b2), (b2, b3), (b3, b4)]: arrow(ax, r(a_), l(b_))
g = box(ax, 0.755, 0.635, 0.24, 0.125, 'Optional class-wise GAN\n×2 per class, training\npartition only (no gain)', 'white', '#888888', ls='--')
arrow(ax, btm(b4), t(g), color='#888888', ls='--')
yb, hb = 0.40, 0.17
B1 = box(ax, 0.005, yb, 0.31, hb, 'EEGNet branch (1×178×1)\nConv2D 16@1×32\nDepthwise ×2, SepConv 32, 64\n→ 704-d', C_B1, E_B1)
B2 = box(ax, 0.34, yb, 0.30, hb, 'Temporal branch (178×1)\nConv1D 32/64/128\nk = 7/5/3, BiLSTM 2×64\n→ 128-d', C_B2, E_B2)
B3 = box(ax, 0.665, yb, 0.33, hb, 'PSD branch (5 band powers)\nWelch, 0.5–40 Hz\nDense 128/64/32\n→ 32-d', C_B3, E_B3)
ybar = 0.665
line(ax, [0.16, 0.755], [ybar, ybar])
ax.text(0.40, ybar + 0.012, 'denoised segments (+ synthetic in training if GAN used)', ha='center', va='bottom', fontsize=7, transform=ax.transAxes)
for x in (B1[0] + B1[2] / 2, B2[0] + B2[2] / 2, 0.71):
    arrow(ax, (x, ybar), (x, yb + hb))
yf, hf = 0.20, 0.12
F = box(ax, 0.005, yf, 0.435, hf, 'Concatenate (864-d)\nDense 256 / 128 / 64 → Softmax (3)', C_FU, E_FU)
arrow(ax, btm(B1), (B1[0] + B1[2] / 2, yf + hf))
arrow(ax, btm(B2), (0.40, yf + hf))
arrow(ax, (0.71, yb), (0.43, yf + hf))
D = box(ax, 0.495, yf, 0.50, hf, 'Pre-Seizure if p ≥ 0.37 (tuned on validation),\notherwise argmax: Non-Seizure, Pre-Seizure\n(epileptogenic-zone interictal) or Seizure', C_FU, E_FU)
arrow(ax, r(F), l(D))
box(ax, 0.005, 0.0, 0.99, 0.135,
    'Evaluation (Section 4): one saved set of test predictions; cluster bootstrap over recordings;\n'
    'grouped 5-fold CV; measured ablation; no-GAN, within-modality and segment-split controls', 'white', '#AAAAAA')
fig.savefig('figure1_pipeline.png')
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 4.8)); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
lanes = [
    ('Branch 1: EEGNet', C_B1, E_B1, 0.70, ['Input\n1×178×1', 'Conv2D\n16, 1×32\nBN', 'Depthwise\nD = 2\nBN, ELU', 'AvgPool\n1×4\nDrop 0.5',
                                            'SepConv\n32, 1×8\nPool, Drop', 'SepConv\n64, 1×4\nDrop 0.5', 'Flatten\n704-d']),
    ('Branch 2: temporal Conv1D + BiLSTM', C_B2, E_B2, 0.40, ['Input\n178×1', 'Conv1D\n32, k = 7\nPool 2', 'Conv1D\n64, k = 5\nPool 2', 'Conv1D\n128, k = 3\n44 steps',
                                                             'BiLSTM\n2 × 64\ndrop 0.3', 'Dropout\n0.4', 'Output\n128-d']),
    ('Branch 3: PSD band power', C_B3, E_B3, 0.10, ['Input\n5 bands', 'Layer\nNorm', 'Dense 128\nBN\nDrop 0.3', 'Dense 64\nDrop 0.3',
                                                   'Dense 32\nDrop 0.2', 'Output\n32-d']),
]
n, gap, x0, xr = 7, 0.012, 0.005, 0.745
bw = (xr - x0 - (n - 1) * gap) / n; bh = 0.18
outs = []
for title, fc, ec, y, items in lanes:
    ax.text(x0, y + bh + 0.02, title, fontsize=8, fontweight='bold', transform=ax.transAxes, va='bottom')
    prev = None
    for i, s in enumerate(items):
        bx = box(ax, x0 + i * (bw + gap), y, bw, bh, s, fc, ec)
        if prev: arrow(ax, r(prev), l(bx))
        prev = bx
    outs.append(prev)
fx, fw = 0.80, 0.195
ax.text(fx, 0.90, 'Fusion head', fontsize=8, fontweight='bold', transform=ax.transAxes, va='bottom')
spec = [('Concatenate\n864-d', 0.74), ('Dense 256, BN\nDropout 0.4', 0.56), ('Dense 128, BN\nDropout 0.3', 0.38),
        ('Dense 64\nDropout 0.2', 0.20), ('Dense 3\nSoftmax', 0.02)]
fb = [box(ax, fx, y, fw, 0.13, s, C_FU, E_FU) for s, y in spec]
for a_, b_ in zip(fb[:-1], fb[1:]): arrow(ax, btm(a_), t(b_))
xbus = 0.772; ycat = fb[0][1] + 0.065
for o in outs: line(ax, [r(o)[0], xbus], [r(o)[1], r(o)[1]])
line(ax, [xbus, xbus], [r(outs[-1])[1], ycat])
arrow(ax, (xbus, ycat), (fx, ycat))
ax.text(xr, 0.035, 'All activations ELU;\nBN = batch normalisation', ha='right', va='center', fontsize=7, transform=ax.transAxes)
fig.savefig('figure5_branches.png')
plt.close(fig)
