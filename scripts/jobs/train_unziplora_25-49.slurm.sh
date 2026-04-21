#!/bin/bash
#SBATCH --job-name=lora-unzip-25-49
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --time=1:0:0
#SBATCH --output=train-unziplora-25-49-%j.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=igorgulu21@ku.edu.tr

module load conda3/latest
module load cuda

ENV_NAME=lora-zoo

if conda env list | grep -q "$ENV_NAME"; then
    echo "Activating existing conda env: $ENV_NAME"
else
    echo "Creating new conda env: $ENV_NAME"
    conda create -n "$ENV_NAME" python=3.11.2 -y
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT" || exit 1

pip install -r requirements.txt

python3 scripts/train_lora_zoo.py \
  --trainer unziplora \
  --range 25-49 \
  --job-label "unziplora-25-49"
