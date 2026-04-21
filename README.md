# lora_zoo

**Repository:** [github.com/idil-gorgulu/lora-zoo](https://github.com/idil-gorgulu/lora-zoo)

Training pipeline to fine-tune **B-LoRA** and **UnZipLoRA** on the images in `_dataset_/`, with SLURM job scripts for cluster runs.

Upstream code is vendored under `blora/` ([B-LoRA](https://github.com/yardenfren1996/B-LoRA)) and `unziplora/` ([UnZipLoRA](https://github.com/changLiu77/UnZipLoRA)).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Configure Accelerate once if needed: `accelerate config`

## Train (local)

```bash
python scripts/train_lora_zoo.py --trainer blora --range 0-24
```

See `python scripts/train_lora_zoo.py --help` for `--trainer`, `--range`, and legacy `--phase` options.

## Cluster (SLURM)

```bash
sbatch scripts/jobs/train_blora_00-24.slurm.sh
# … other jobs under scripts/jobs/
```

Trained weights are written under `_trained_loras/` (ignored by git).
