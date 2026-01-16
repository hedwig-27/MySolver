#!/usr/bin/env bash
set -euo pipefail

python datasets_gen/generate_advection1d.py
python datasets_gen/validate_advection1d.py
python datasets_gen/generate_burgers1d.py
python datasets_gen/validate_burgers1d.py
python datasets_gen/generate_diffusion1d.py
python datasets_gen/validate_diffusion1d.py
python embeddings/build_eq_embed_minilm.py
python train_fno.py --config configs/gen_advection_fno.yaml
python train_fno.py --config configs/gen_burgers_fno.yaml
python train_fno.py --config configs/gen_diffusion_fno.yaml
python train_unisolver_v1.py --config configs/gen_multi_unisolver.yaml
