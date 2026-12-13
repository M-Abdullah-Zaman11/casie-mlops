"""Figures for the IEEE report (vector PDF, single-column width). Usage: python scripts/make_figures.py <outdir>"""
import json, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # validated: encoder / SLM / lexicon
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
W = 3.45
A = json.load(open("results/analysis_encoders_test.json")); S = json.load(open("results/analysis_slm_test.json"))

# Fig 1: test F1 with 95% CI
rows = [("B1 Qwen 3-shot", S["B1"]["strict"], S["ci95"]["B1 strict"], ORANGE),
        ("B0 Qwen zero-shot", S["B0"]["strict"], S["ci95"]["B0 strict"], ORANGE),
        ("B2 Qwen + LoRA", S["B2"]["strict"], S["ci95"]["B2 strict"], ORANGE),
        ("E0 Lexicon", A["E0"]["scores"], S["ci95"]["E0"], AQUA),
        ("E1 DistilBERT", A["E1"]["scores"], S["ci95"]["E1"], BLUE),
        ("E2 RoBERTa-base", A["E2"]["scores"], S["ci95"]["E2"], BLUE)]
fig, ax = plt.subplots(figsize=(W, 2.0))
for i, (lab, s, ci, c) in enumerate(rows):
    f = s["trigger_cls"]["f1"]
    ax.barh(i, f, height=0.62, color=c, edgecolor="#fcfcfb", linewidth=1)
    ax.errorbar(f, i, xerr=[[f - ci[0]], [ci[1] - f]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=2)
    ax.text(ci[1] + 0.012, i, f"{f:.3f}", va="center", color=INK, fontsize=7)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0, 0.8); ax.set_xlabel("Test F1 (exact span + type), 95% bootstrap CI")
ax.xaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Encoder"), Patch(color=AQUA, label="Lexicon"), Patch(color=ORANGE, label="Generative SLM")],
          loc="lower right", fontsize=6.5, handlelength=1)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_test_f1.pdf"); plt.close(fig)

# Fig 2: dev F1 per epoch, small multiples
fig, axs = plt.subplots(1, 2, figsize=(W, 1.6), sharey=True)
for ax, (fam, title) in zip(axs, (("E1", "E1 DistilBERT-cased"), ("E2", "E2 RoBERTa-base"))):
    for seed, mk in zip((13, 21, 42), ("o", "s", "^")):
        r = json.load(open(f"results/encoder/runs/{fam}_s{seed}/results.json"))
        ax.plot([e["epoch"] for e in r["epochs"]], [e["dev_f1"] for e in r["epochs"]], color=BLUE, lw=1.2, marker=mk, ms=3.2,
                markeredgecolor="#fcfcfb", markeredgewidth=0.5, label=f"seed {seed}")
    ax.set_title(title, fontsize=7.5, color=INK); ax.set_xlabel("Epoch"); ax.set_xticks(range(1, 9))
    ax.yaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True); ax.set_ylim(0, 0.7)
axs[0].set_ylabel("Dev F1"); axs[1].legend(loc="lower right", fontsize=6, handlelength=1.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_encoder_dev.pdf"); plt.close(fig)

# Fig 3: LoRA training loss
tl = json.load(open("results/slm/runs/B2/train_log.json"))
pts = [(h["step"], h["loss"]) for h in tl["log_history"] if "loss" in h]
fig, ax = plt.subplots(figsize=(W, 1.35))
ax.plot(*zip(*pts), color=ORANGE, lw=1.2, marker="o", ms=3.5, markeredgecolor="#fcfcfb", markeredgewidth=0.5)
ax.set_xlabel("Optimizer step (66 = 1 epoch, effective batch 16)"); ax.set_ylabel("Train loss")
ax.set_xlim(0, 66); ax.set_ylim(0, 0.5); ax.yaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_lora_loss.pdf"); plt.close(fig)

# Fig 4: error taxonomy counts
cats = [("correct", "Correct"), ("wrong_type", "Wrong\ntype"), ("boundary", "Boundary\nerror"),
        ("spurious", "Spurious\n(FP)"), ("missed", "Missed\n(FN)")]
series = [("E0 Lexicon", A["E0"]["errors"], AQUA), ("E2 RoBERTa", A["E2"]["errors"], BLUE), ("B2 Qwen+LoRA", S["B2_error_taxonomy_grounded_preds"], ORANGE)]
fig, ax = plt.subplots(figsize=(W, 1.85))
bw = 0.26
for j, (lab, e, c) in enumerate(series):
    xs = [i + (j - 1) * bw for i in range(len(cats))]
    ax.bar(xs, [e.get(k, 0) for k, _ in cats], width=bw - 0.03, color=c, label=lab, edgecolor="#fcfcfb", linewidth=0.8)
ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[1] for c in cats], fontsize=6.5)
ax.set_ylabel("Count (test)"); ax.yaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
ax.legend(fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1, columnspacing=1)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_errors.pdf"); plt.close(fig)
print("ok")
