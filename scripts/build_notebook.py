"""Build self-contained Colab notebooks: the project code (src/, scripts/, tests/) is embedded as a
base64 zip so the user uploads one .ipynb. Usage: python scripts/build_notebook.py"""
import base64, io, json, os, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASIE_COMMIT = "2c8beef56d48e8de6599891c6a5e0e5f0d82e20c"
TEXTEE_COMMIT = "567baa9bf8461daf9d53c8afc5bbf3938b365dd3"


def code_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in ("src", "scripts", "tests"):
            for dp, _, fs in os.walk(os.path.join(ROOT, d)):
                for f in fs:
                    if f.endswith((".py", ".txt")):
                        full = os.path.join(dp, f)
                        z.write(full, os.path.relpath(full, ROOT))
    return base64.b64encode(buf.getvalue()).decode()


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


SETUP = [
    cell("# Setup (run once per Colab session)\nRuntime → Change runtime type → **GPU** (L4 or A100). Then Runtime → Run all.", "markdown"),
    cell("""import os, subprocess
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/cyber-event-detection'   # results persist here
os.makedirs(OUT, exist_ok=True)
!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
    None,  # code cell filled in build()
    cell('!pip -q uninstall -y torchao   # Colab ships an old torchao that makes peft crash on import\n!pip -q install -U "transformers>=4.56" "peft>=0.17" accelerate datasets pytest'),
    cell(f"""%cd /content
!git clone -q https://github.com/Ebiquity/CASIE casie && git -C casie checkout -q {CASIE_COMMIT}
!git clone -q https://github.com/ej0cl6/TextEE textee && git -C textee checkout -q {TEXTEE_COMMIT}
%cd /content/project
!python scripts/prepare_data.py --casie /content/casie/data/annotation --textee /content/textee/data/preprocessing/casie --out data/processed > /dev/null
!CASIE=/content/casie/data/annotation PYTHONPATH=src python -m pytest tests -q -k "not textee_gold and not window"
!cp data/processed/manifest.json $OUT/"""),
]

ENCODER = [
    cell("# E1 / E2 — encoder token classification\nModel selection uses **dev only**; test scores are produced for each pre-specified model for the final comparison table. Each run ≈ 3–8 min on an L4.", "markdown"),
    cell("""%cd /content/project
# window-merge correctness test with a real tokenizer (must pass before training)
!TOKENIZER=distilbert/distilbert-base-cased MAXLEN=128 PYTHONPATH=src python -m pytest tests -q -k window"""),
    cell("""# E1: DistilBERT-cased, 3 seeds
for seed in (13, 21, 42):
    !PYTHONPATH=src python -m eventdet.train_encoder --model distilbert/distilbert-base-cased --out runs/E1_s{seed} --seed {seed} --eval_test 2>&1 | grep -v -i "warn\\|it/s"
    !mkdir -p $OUT/runs/E1_s{seed} && cp runs/E1_s{seed}/*.json $OUT/runs/E1_s{seed}/"""),
    cell("""# E2: RoBERTa-base (stronger encoder, same pipeline), 3 seeds
for seed in (13, 21, 42):
    !PYTHONPATH=src python -m eventdet.train_encoder --model FacebookAI/roberta-base --lr 3e-5 --out runs/E2_s{seed} --seed {seed} --eval_test 2>&1 | grep -v -i "warn\\|it/s"
    !mkdir -p $OUT/runs/E2_s{seed} && cp runs/E2_s{seed}/*.json $OUT/runs/E2_s{seed}/"""),
    cell("""import json, glob, statistics as st
rows = {}
for f in sorted(glob.glob('runs/E*/results.json')):
    r = json.load(open(f)); k = f.split('/')[1].rsplit('_s', 1)[0]
    rows.setdefault(k, []).append((r['dev']['trigger_cls']['f1'], r['test']['trigger_cls']['f1'], r['test']['macro_f1'], r['train_seconds']))
for k, v in rows.items():
    d, t, m, s = zip(*v)
    print(f"{k}: dev F1 {st.mean(d):.4f}±{st.pstdev(d):.4f} | test F1 {st.mean(t):.4f}±{st.pstdev(t):.4f} | test macro {st.mean(m):.4f} | train {st.mean(s):.0f}s  (n={len(v)})")
# keep the best-dev checkpoint of the best-dev model family for the app
best = max(glob.glob('runs/E*/results.json'), key=lambda f: json.load(open(f))['dev']['trigger_cls']['f1'])
print('best dev run:', best)
!rm -rf $OUT/encoder_best && cp -r {best.rsplit('/',1)[0]}/best $OUT/encoder_best
!cd $OUT && zip -qr /content/encoder_results.zip runs manifest.json
from google.colab import files; files.download('/content/encoder_results.zip')"""),
]

SLM = [
    cell("# Track B — Qwen2.5-1.5B-Instruct: base vs LoRA fine-tuned\nSame prompt, output schema, greedy decoding, parser, grounding and scorer for every condition. B0 = zero-shot base, B1 = 3-shot base (shots fixed from train), B2 = LoRA fine-tuned (zero-shot prompt, 2 epochs). The fine-tuned epoch is chosen on **dev**; test is run once per condition. **Use an L4 or A100 runtime (not T4).** Training checkpoints go straight to Google Drive every ~22 steps and resume automatically: if the runtime disconnects, reconnect, re-run the setup cells and then just re-run the cell that was running. Finished steps are skipped.", "markdown"),
    cell("""%cd /content/project
import os, json, glob, shutil
def save(run):  # copy a run's result JSONs to Drive
    os.makedirs(f'{OUT}/runs/{run}', exist_ok=True)
    for f in glob.glob(f'runs/{run}/*.json'): shutil.copy(f, f'{OUT}/runs/{run}/')
# restore anything finished in an earlier session
for run in ('B0', 'B1'):
    for f in glob.glob(f'{OUT}/runs/{run}/*.json'):
        os.makedirs(f'runs/{run}', exist_ok=True); shutil.copy(f, f'runs/{run}/')
B2 = f'{OUT}/runs/B2'
print({r: sorted(os.listdir(f'runs/{r}')) for r in ('B0', 'B1') if os.path.isdir(f'runs/{r}')})"""),
    cell("""# B2: LoRA fine-tuning on train. Resumable; watch the progress bar. Expect ~1-2 s per example on an L4.
!PYTHONPATH=src python -m eventdet.slm train --out {B2} --epochs 2 --resume
print(sorted(os.listdir(B2)))"""),
    cell("""# B0 and B1 on dev (base model, no training); skipped if already done
if not os.path.exists('runs/B0/dev_results.json'):
    !PYTHONPATH=src python -m eventdet.slm eval --mode zero --part dev --out runs/B0 2>&1 | grep -v -i "warn\\|generated"
    save('B0')
if not os.path.exists('runs/B1/dev_results.json'):
    !PYTHONPATH=src python -m eventdet.slm eval --mode few --part dev --bs 8 --out runs/B1 2>&1 | grep -v -i "warn\\|generated"
    save('B1')"""),
    cell("""# choose the fine-tuned epoch on dev
dev = {}
for e in (1, 2):
    if not os.path.exists(f'runs/B2_e{e}/dev_results.json'):
        !PYTHONPATH=src python -m eventdet.slm eval --mode zero --adapter {B2}/epoch{e} --part dev --out runs/B2_e{e} 2>&1 | grep -v -i "warn\\|generated"
        save(f'B2_e{e}')
    dev[e] = json.load(open(f'runs/B2_e{e}/dev_results.json'))['scores']['trigger_cls']['f1']
BEST = max(dev, key=dev.get); print('dev F1 by epoch:', dev, '-> selected epoch', BEST)
json.dump({'dev_f1_by_epoch': dev, 'selected_epoch': BEST}, open(f'{B2}/selection.json', 'w'))"""),
    cell("""# held-out TEST: one run per condition (skipped if already done)
if not os.path.exists('runs/B2_e%d/test_results.json' % BEST):
    !PYTHONPATH=src python -m eventdet.slm eval --mode zero --adapter {B2}/epoch{BEST} --part test --out runs/B2_e{BEST} 2>&1 | grep -v -i "warn\\|generated"
    save(f'B2_e{BEST}')
if not os.path.exists('runs/B0/test_results.json'):
    !PYTHONPATH=src python -m eventdet.slm eval --mode zero --part test --out runs/B0 2>&1 | grep -v -i "warn\\|generated"
    save('B0')
if not os.path.exists('runs/B1/test_results.json'):
    !PYTHONPATH=src python -m eventdet.slm eval --mode few --part test --bs 8 --out runs/B1 2>&1 | grep -v -i "warn\\|generated"
    save('B1')"""),
    cell("""for run in ('B0', 'B1', f'B2_e{BEST}'):
    for part in ('dev', 'test'):
        r = json.load(open(f'runs/{run}/{part}_results.json')); s = r['scores']
        print(f"{run:6s} {part:4s} F1 {s['trigger_cls']['f1']:.4f}  P {s['trigger_cls']['precision']:.3f}  R {s['trigger_cls']['recall']:.3f}  id-F1 {s['trigger_id']['f1']:.4f}  macro {s['macro_f1']:.4f}  {r['sec_per_segment']}s/seg  {r['stats']}")
!cd $OUT && zip -qr /content/slm_results.zip runs/B0 runs/B1 runs/B2/selection.json runs/B2/train_log.json runs/B2_e*
from google.colab import files; files.download('/content/slm_results.zip')"""),
]


def build():
    unpack = cell(f"""import base64, io, zipfile, os
CODE = '{code_zip()}'
os.makedirs('/content/project', exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall('/content/project')
print(sorted(os.listdir('/content/project/src/eventdet')))""")
    setup = [c if c is not None else unpack for c in SETUP]
    os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
    for name, body in (("01_encoder_colab.ipynb", ENCODER), ("02_slm_qwen_colab.ipynb", SLM)):
        nb = {"cells": setup + body, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}},
              "nbformat": 4, "nbformat_minor": 5}
        path = os.path.join(ROOT, "notebooks", name)
        json.dump(nb, open(path, "w"), indent=1)
        print(path)


if __name__ == "__main__":
    build()
