#!/usr/bin/env python3
"""
Run B-LoRA and UnZipLoRA training for each image in _dataset_/ (00.jpg … 49.jpg).

Two ways to select work (mutually exclusive):

  A) Explicit (good for parallel batch jobs):
       --trainer blora|unziplora --start N --end M
     or --trainer ... --range N-M     (inclusive indices 0–49)

  B) Legacy phase numbers:
       --phase 1|2|3|4

Outputs: _trained_loras/blora/<id>/ and _trained_loras/unziplora/<id>/...

Prompts use only the numeric id for placeholders to avoid semantic leakage.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BLORA_SCRIPT = REPO_ROOT / "blora" / "train_dreambooth_b-lora_sdxl.py"
UNZIP_SCRIPT = REPO_ROOT / "unziplora" / "train_unziplora.py"
DATASET_DIR = REPO_ROOT / "_dataset_"
OUT_BLORA = REPO_ROOT / "_trained_loras" / "blora"
OUT_UNZIP = REPO_ROOT / "_trained_loras" / "unziplora"

DEFAULT_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"


def image_ids(start: int, end: int) -> list[str]:
    return [f"{i:02d}" for i in range(start, end + 1)]


def prompts_for_id(img_id: str) -> dict:
    """Neutral prompts: only the numeric token (same for v / c / s)."""
    n = img_id
    return {
        "image_id": n,
        "blora_instance_prompt": f"A {n}",
        "unziplora_instance_prompt": f"A {n} in {n} style",
        "unziplora_content_forward_prompt": f"A {n}",
        "unziplora_style_forward_prompt": f"An image in {n} style",
        "inference_prompt_examples": [
            f"A {n} in {n} style",
            f"An image in {n} style",
            f"A {n} subject",
        ],
    }


def write_manifest(path: Path) -> None:
    rows = [prompts_for_id(f"{i:02d}") for i in range(50)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def has_blora_output(out_dir: Path) -> bool:
    if not out_dir.is_dir():
        return False
    for p in out_dir.rglob("*.safetensors"):
        return True
    return False


def has_unziplora_output(base: Path) -> bool:
    c = Path(f"{base}_content")
    s = Path(f"{base}_style")
    if not c.is_dir() or not s.is_dir():
        return False
    return any(c.rglob("*.safetensors")) and any(s.rglob("*.safetensors"))


def copy_single_image(src: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    shutil.copy2(src, dst)


def cuda_ok() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def accelerate_launch(
    *,
    cwd: Path,
    script: Path,
    train_args: list[str],
    mixed_precision: str,
) -> int:
    cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--num_processes",
        "1",
        "--mixed_precision",
        mixed_precision,
        str(script),
        *train_args,
    ]
    env = os.environ.copy()
    print("\n+ ", " ".join(cmd), "\n", flush=True)
    return subprocess.call(cmd, cwd=str(cwd), env=env)


def train_blora_one(
    img_id: str,
    *,
    pretrained: str,
    max_train_steps: int,
    skip_existing: bool,
    use_8bit_adam: bool,
    mixed_precision: str,
) -> int:
    OUT_BLORA.mkdir(parents=True, exist_ok=True)
    out_dir = OUT_BLORA / img_id
    if skip_existing and has_blora_output(out_dir):
        print(f"[skip] B-LoRA {img_id}: already has weights under {out_dir}")
        return 0

    src_img = DATASET_DIR / f"{img_id}.jpg"
    if not src_img.is_file():
        print(f"[error] Missing {src_img}", file=sys.stderr)
        return 1

    pr = prompts_for_id(img_id)
    instance_prompt = pr["blora_instance_prompt"]

    with tempfile.TemporaryDirectory(prefix=f"lora_zoo_blora_{img_id}_") as tmp:
        tmp_path = Path(tmp)
        copy_single_image(src_img, tmp_path)

        extra = []
        if use_8bit_adam:
            extra.append("--use_8bit_adam")

        train_args = [
            f"--pretrained_model_name_or_path={pretrained}",
            f"--instance_data_dir={tmp_path}",
            f"--output_dir={out_dir}",
            f"--instance_prompt={instance_prompt}",
            "--resolution=1024",
            "--rank=64",
            "--train_batch_size=1",
            "--learning_rate=5e-5",
            "--lr_scheduler=constant",
            "--lr_warmup_steps=0",
            f"--max_train_steps={max_train_steps}",
            "--checkpointing_steps=999999",
            "--seed=0",
            "--gradient_checkpointing",
            "--mixed_precision",
            mixed_precision,
            "--report_to=tensorboard",
            *extra,
        ]
        return accelerate_launch(
            cwd=REPO_ROOT / "blora",
            script=BLORA_SCRIPT,
            train_args=train_args,
            mixed_precision=mixed_precision,
        )


def train_unziplora_one(
    img_id: str,
    *,
    pretrained: str,
    max_train_steps: int,
    skip_existing: bool,
    use_8bit_adam: bool,
    mixed_precision: str,
) -> int:
    OUT_UNZIP.mkdir(parents=True, exist_ok=True)
    out_base = OUT_UNZIP / img_id / "model"
    if skip_existing and has_unziplora_output(out_base):
        print(f"[skip] UnZipLoRA {img_id}: already has content+style under {out_base}_*")
        return 0

    src_img = DATASET_DIR / f"{img_id}.jpg"
    if not src_img.is_file():
        print(f"[error] Missing {src_img}", file=sys.stderr)
        return 1

    pr = prompts_for_id(img_id)

    with tempfile.TemporaryDirectory(prefix=f"lora_zoo_unzip_{img_id}_") as tmp:
        tmp_path = Path(tmp)
        copy_single_image(src_img, tmp_path)

        extra = []
        if use_8bit_adam:
            extra.append("--use_8bit_adam")

        train_args = [
            f"--pretrained_model_name_or_path={pretrained}",
            f"--instance_data_dir={tmp_path}",
            f"--output_dir={out_base}",
            f"--instance_prompt={pr['unziplora_instance_prompt']}",
            f"--content_forward_prompt={pr['unziplora_content_forward_prompt']}",
            f"--style_forward_prompt={pr['unziplora_style_forward_prompt']}",
            "--rank=64",
            "--resolution=1024",
            "--train_batch_size=1",
            "--content_learning_rate=0.00005",
            "--style_learning_rate=0.00005",
            "--weight_learning_rate=0.005",
            "--similarity_lambda=0.5",
            "--sample_times=3",
            "--column_ratio=0.1",
            "--lr_warmup_steps=0",
            f"--max_train_steps={max_train_steps}",
            "--checkpointing_steps=999999",
            "--mixed_precision",
            mixed_precision,
            "--seed=0",
            "--gradient_checkpointing",
            "--report_to=tensorboard",
            "--num_validation_images=0",
            *extra,
        ]
        return accelerate_launch(
            cwd=REPO_ROOT / "unziplora",
            script=UNZIP_SCRIPT,
            train_args=train_args,
            mixed_precision=mixed_precision,
        )


PHASE_IMAGES = {
    1: ("blora", image_ids(0, 24)),
    2: ("blora", image_ids(25, 49)),
    3: ("unziplora", image_ids(0, 24)),
    4: ("unziplora", image_ids(25, 49)),
}


def parse_inclusive_range(spec: str) -> tuple[int, int]:
    """Parse '0-24' or '0:24' into (0, 24)."""
    spec = spec.strip()
    for sep in "-", ":":
        if sep in spec:
            a, b = spec.split(sep, 1)
            return int(a.strip()), int(b.strip())
    raise ValueError(f"Invalid --range {spec!r}; use e.g. 0-24 or 25:49")


def validate_index_range(start: int, end: int) -> None:
    if start < 0 or end > 49 or start > end:
        raise ValueError(f"Need 0 <= start <= end <= 49; got start={start}, end={end}")


def run_job(
    trainer: str,
    ids: list[str],
    *,
    job_label: str | None,
    pretrained: str,
    blora_steps: int,
    unziplora_steps: int,
    skip_existing: bool,
    use_8bit_adam: bool,
    mixed_precision: str,
) -> int:
    label = job_label or f"{trainer} {ids[0]}..{ids[-1]}"
    print(f"\n========== {label} ==========\n", flush=True)
    for img_id in ids:
        if trainer == "blora":
            code = train_blora_one(
                img_id,
                pretrained=pretrained,
                max_train_steps=blora_steps,
                skip_existing=skip_existing,
                use_8bit_adam=use_8bit_adam,
                mixed_precision=mixed_precision,
            )
        else:
            code = train_unziplora_one(
                img_id,
                pretrained=pretrained,
                max_train_steps=unziplora_steps,
                skip_existing=skip_existing,
                use_8bit_adam=use_8bit_adam,
                mixed_precision=mixed_precision,
            )
        if code != 0:
            print(
                f"[error] Job {label!r} failed on image {img_id} (exit {code})",
                file=sys.stderr,
            )
            return code
    return 0


def run_phase(
    phase: int,
    *,
    job_label: str | None,
    pretrained: str,
    blora_steps: int,
    unziplora_steps: int,
    skip_existing: bool,
    use_8bit_adam: bool,
    mixed_precision: str,
) -> int:
    kind, ids = PHASE_IMAGES[phase]
    return run_job(
        kind,
        ids,
        job_label=job_label or f"phase-{phase}",
        pretrained=pretrained,
        blora_steps=blora_steps,
        unziplora_steps=unziplora_steps,
        skip_existing=skip_existing,
        use_8bit_adam=use_8bit_adam,
        mixed_precision=mixed_precision,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch B-LoRA / UnZipLoRA training for lora_zoo dataset.",
        epilog=(
            "Parallel batch examples (four terminals / SLURM jobs):\n"
            "  %(prog)s --trainer blora --range 0-24\n"
            "  %(prog)s --trainer blora --start 25 --end 49\n"
            "  %(prog)s --trainer unziplora --range 0-24\n"
            "  %(prog)s --trainer unziplora --range 25-49 --job-label unzip-25-49\n"
            "Legacy: %(prog)s --phase 1   # same as blora 0-24"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--trainer",
        choices=["blora", "unziplora"],
        help="Which training stack to run (use with --start/--end or --range).",
    )
    parser.add_argument(
        "--start",
        type=int,
        metavar="N",
        help="First image index (0–49), inclusive. Pair with --end.",
    )
    parser.add_argument(
        "--end",
        type=int,
        metavar="N",
        help="Last image index (0–49), inclusive. Pair with --start.",
    )
    parser.add_argument(
        "--range",
        metavar="START-END",
        help="Inclusive index range as one token, e.g. 0-24 or 25:49. Alternative to --start/--end.",
    )
    parser.add_argument(
        "--job-label",
        default=None,
        help="Label printed in log banners (useful when running parallel batch jobs).",
    )
    parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2, 3, 4],
        nargs="+",
        help="Legacy preset: 1=BLORA 00-24, 2=BLORA 25-49, 3=UnZip 00-24, 4=UnZip 25-49. "
        "Do not combine with --trainer/--range/--start/--end.",
    )
    parser.add_argument("--pretrained_model_name_or_path", default=DEFAULT_MODEL)
    parser.add_argument("--blora_max_train_steps", type=int, default=1000)
    parser.add_argument("--unziplora_max_train_steps", type=int, default=600)
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        default=True,
        help="Skip an image if safetensors already exist in its output folder (default: on).",
    )
    parser.add_argument(
        "--no_skip_existing",
        action="store_true",
        help="Re-train even if outputs already exist.",
    )
    parser.add_argument(
        "--write_manifest_only",
        action="store_true",
        help="Write lora_zoo_prompt_manifest.json and exit.",
    )
    parser.add_argument(
        "--mixed_precision",
        default="fp16",
        choices=["no", "fp16", "bf16"],
        help="Passed to accelerate launch and training scripts.",
    )
    parser.add_argument(
        "--force_8bit_adam",
        action="store_true",
        help="Use 8-bit Adam even without CUDA (usually fails on CPU/MPS).",
    )
    args = parser.parse_args()

    manifest_path = REPO_ROOT / "lora_zoo_prompt_manifest.json"
    write_manifest(manifest_path)
    print(f"Wrote {manifest_path}")

    if args.write_manifest_only:
        return 0

    skip_existing = args.skip_existing and not args.no_skip_existing
    use_8bit = args.force_8bit_adam or cuda_ok()
    if not use_8bit:
        print("Note: CUDA not available — training without --use_8bit_adam (more VRAM).")

    uses_phase = bool(args.phase)
    uses_trainer = args.trainer is not None
    uses_start_end = args.start is not None or args.end is not None
    uses_range = args.range is not None

    if uses_phase and (uses_trainer or uses_start_end or uses_range):
        parser.error("Use either --phase ... OR (--trainer with --range or --start/--end), not both.")

    if (uses_range or uses_start_end) and not uses_trainer:
        parser.error("--range / --start / --end require --trainer blora or --trainer unziplora.")

    if uses_trainer:
        start: int | None = args.start
        end: int | None = args.end
        if uses_range:
            if uses_start_end:
                parser.error("Use either --range or --start/--end, not both.")
            try:
                start, end = parse_inclusive_range(args.range)
            except ValueError as e:
                parser.error(str(e))
        else:
            if start is None or end is None:
                parser.error("--trainer requires --range START-END or both --start and --end (0–49).")
        assert start is not None and end is not None
        try:
            validate_index_range(start, end)
        except ValueError as e:
            parser.error(str(e))
        ids = image_ids(start, end)
        code = run_job(
            args.trainer,
            ids,
            job_label=args.job_label,
            pretrained=args.pretrained_model_name_or_path,
            blora_steps=args.blora_max_train_steps,
            unziplora_steps=args.unziplora_max_train_steps,
            skip_existing=skip_existing,
            use_8bit_adam=use_8bit,
            mixed_precision=args.mixed_precision,
        )
        return code

    if uses_phase:
        for ph in sorted(set(args.phase)):
            code = run_phase(
                ph,
                job_label=args.job_label,
                pretrained=args.pretrained_model_name_or_path,
                blora_steps=args.blora_max_train_steps,
                unziplora_steps=args.unziplora_max_train_steps,
                skip_existing=skip_existing,
                use_8bit_adam=use_8bit,
                mixed_precision=args.mixed_precision,
            )
            if code != 0:
                return code
        return 0

    parser.error(
        "Specify a mode: --trainer blora|unziplora with --range 0-24 (or --start N --end N), "
        "or --phase 1 2 3 4. Use --help for examples."
    )


if __name__ == "__main__":
    sys.exit(main())
