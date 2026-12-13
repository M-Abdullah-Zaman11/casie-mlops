"""Kaggle variant of the Qwen notebook (no Google Drive; outputs in /kaggle/working). Usage: python scripts/build_kaggle_notebook.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from build_notebook import ROOT, CASIE_COMMIT, TEXTEE_COMMIT, cell, code_zip

W = "/kaggle/working"
cells = [
    cell("# Track B on Kaggle — Qwen2.5-1.5B-Instruct: LoRA fine-tuned (B2) + held-out test for B0/B1/B2\n"
         "**Before running:** right panel → Settings → **Accelerator: GPU T4 x2** (or P100) and **Internet: On** (needs a phone-verified account). "
         "Keep this tab open while it runs. Base-model dev results (B0/B1) were produced earlier on Colab and are merged afterwards, so they are not re-run here. "
         "Training is resumable: if the kernel restarts, re-run the setup cells and the training cell.", "markdown"),
    cell(f"""import base64, io, zipfile, os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'   # use one GPU only (no model sharding across the two T4s)
CODE = '{code_zip()}'
os.makedirs('{W}/project', exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall('{W}/project')
print(sorted(os.listdir('{W}/project/src/eventdet')))"""),
    cell(f"""!pip -q uninstall -y torchao
!pip -q install -U "transformers>=4.56" "peft>=0.17" accelerate datasets pytest
%cd {W}
!git clone -q https://github.com/Ebiquity/CASIE casie && git -C casie checkout -q {CASIE_COMMIT}
!git clone -q https://github.com/ej0cl6/TextEE textee && git -C textee checkout -q {TEXTEE_COMMIT}
%cd {W}/project
!python scripts/prepare_data.py --casie {W}/casie/data/annotation --textee {W}/textee/data/preprocessing/casie --out data/processed > /dev/null
!CASIE={W}/casie/data/annotation PYTHONPATH=src python -m pytest tests -q -k "not textee_gold and not window"
!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
    cell(f"""# B2: LoRA fine-tuning. Resumable; the progress bar should show steps within ~2 min.
%cd {W}/project
import os, json, glob
EPOCHS = 1   # 1 epoch = 66 optimizer steps (~40-80 min on a T4, not yet measured). Set 2 only if you have the time.
B2 = '{W}/project/runs/B2'
!PYTHONPATH=src python -m eventdet.slm train --out {{B2}} --epochs {{EPOCHS}} --resume
print(sorted(os.listdir(B2)))"""),
    cell("""# dev score of the fine-tuned adapter(s); pick the epoch on dev
dev = {}
for e in range(1, EPOCHS + 1):
    if not os.path.exists(f'runs/B2_e{e}/dev_results.json'):
        !PYTHONPATH=src python -m eventdet.slm eval --mode zero --adapter {B2}/epoch{e} --part dev --out runs/B2_e{e} 2>&1 | grep -v -i "warn\\|generated"
    dev[e] = json.load(open(f'runs/B2_e{e}/dev_results.json'))['scores']['trigger_cls']['f1']
BEST = max(dev, key=dev.get); print('dev F1 by epoch:', dev, '-> selected epoch', BEST)
json.dump({'dev_f1_by_epoch': dev, 'selected_epoch': BEST}, open(f'{B2}/selection.json', 'w'))"""),
    cell("""# held-out TEST: one run per condition (B2 first, it is the required one). Skipped if already done.
if not os.path.exists(f'runs/B2_e{BEST}/test_results.json'):
    !PYTHONPATH=src python -m eventdet.slm eval --mode zero --adapter {B2}/epoch{BEST} --part test --out runs/B2_e{BEST} 2>&1 | grep -v -i "warn\\|generated"
if not os.path.exists('runs/B0/test_results.json'):
    !PYTHONPATH=src python -m eventdet.slm eval --mode zero --part test --out runs/B0 2>&1 | grep -v -i "warn\\|generated"
if not os.path.exists('runs/B1/test_results.json'):
    !PYTHONPATH=src python -m eventdet.slm eval --mode few --part test --bs 8 --out runs/B1 2>&1 | grep -v -i "warn\\|generated"
"""),
    cell(f"""for run in ('B0', 'B1', f'B2_e{{BEST}}'):
    for part in ('dev', 'test'):
        f = f'runs/{{run}}/{{part}}_results.json'
        if not os.path.exists(f): continue
        r = json.load(open(f)); s = r['scores']
        print(f"{{run:6s}} {{part:4s}} F1 {{s['trigger_cls']['f1']:.4f}}  P {{s['trigger_cls']['precision']:.3f}}  R {{s['trigger_cls']['recall']:.3f}}  id-F1 {{s['trigger_id']['f1']:.4f}}  macro {{s['macro_f1']:.4f}}  {{r['sec_per_segment']}}s/seg  {{r['stats']}}")
import zipfile
with zipfile.ZipFile('{W}/slm_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for pat in ('runs/B0', 'runs/B1', 'runs/B2_e*', 'runs/B2/train_log.json', 'runs/B2/selection.json', f'runs/B2/epoch{{BEST}}'):
        for g in glob.glob(pat):
            if os.path.isdir(g):
                for dp, _, fs in os.walk(g):
                    for fn in fs: z.write(os.path.join(dp, fn))
            else: z.write(g)
print('wrote {W}/slm_results.zip  -> download it from the Output panel (right side, /kaggle/working)')"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}
path = os.path.join(ROOT, "notebooks", "03_slm_qwen_kaggle.ipynb")
json.dump(nb, open(path, "w"), indent=1)
print(path)
