#!/usr/bin/env bash
# ICML 2027 v2 Clean Stage-1 Retraining + Gate 0.2/0.3 Conformer Prior Audit
# Runs strictly on donghui@172.21.1.101:20261 (A100-SXM4-40GB)
set -euo pipefail

cd /home/donghui/lichongrong/lamdiff_v2
export LD_LIBRARY_PATH="/home/donghui/.conda/envs/GEM/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/home/donghui/lichongrong/lamdiff_v2/src"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR=/tmp/mpl_lamdiff
export PYTHONUNBUFFERED=1

PY="/home/donghui/lichongrong/lamdiff/.venv/bin/python"
DATA_ROOT="/home/donghui/lichongrong/lamdiff/data"
OUT_DIR="/home/donghui/lichongrong/lamdiff/outputs/icml2027_v2_clean"
OLD_OUT="/home/donghui/lichongrong/lamdiff/outputs/official_fair_protocol"

mkdir -p "$OUT_DIR/checkpoints/stage1_geom" "$OUT_DIR/arena_checkpoints" "$OUT_DIR/gate0_audit"
ln -sfn "$OLD_OUT/tokenizer_vocab.json" "$OUT_DIR/tokenizer_vocab.json"
ln -sfn "$OLD_OUT/token_ids_cache.pt"   "$OUT_DIR/token_ids_cache.pt"

echo "[$(date '+%F %T')] Launching clean Stage-1 GEOM-Drugs training (40 epochs, lambda_clash=0.2)..."
"$PY" -u -c "
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from lamdiff.data.datasets import ExternalGeomStage1Dataset
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.training.trainer_stage1_2 import Stage12Trainer

out_dir = Path('$OUT_DIR')
geom_pt = Path('$DATA_ROOT/geom_drugs/processed_geom_drugs_stage1_m160000.pt')
geom_entries = torch.load(geom_pt, map_location='cpu', weights_only=False)['entries']
tok_bundle = torch.load(out_dir / 'token_ids_cache.pt', map_location='cpu', weights_only=False)
token_ids_map = tok_bundle['token_ids_map']

tokenizer = TopologyTokenizer()
for t in json.loads((out_dir / 'tokenizer_vocab.json').read_text(encoding='utf-8')):
    tokenizer.register_token(t)

device = torch.device('cuda')
torch.manual_seed(42)
model = BiTriCoupleDiT(
    vocab_size=tokenizer.vocab_size,
    hidden_dim=384,
    num_layers=8,
    num_heads=8,
    num_inducing_queries=32,
    esmc_dim=1152,
    num_props=5,
    max_torsions=16,
    cond_dropout=0.15,
    mlp_ratio=4.0,
    dropout=0.05,
).to(device)

ds = ExternalGeomStage1Dataset(geom_entries, token_ids_map=token_ids_map, max_targets=3, esmc_dim=1152)
loader = DataLoader(ds, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)

trainer = Stage12Trainer(
    model=model,
    tokenizer=tokenizer,
    stage='stage1_geom',
    lr=4.0e-4,
    weight_decay=1.0e-2,
    grad_accum_steps=1,
    bf16=True,
    ema_decay=0.999,
    lambda_mdlm=1.0,
    lambda_torus=1.0,
    lambda_clash=0.2,
    log_dir=out_dir / 'logs' / 'stage1_geom',
    ckpt_dir=out_dir / 'checkpoints' / 'stage1_geom',
    device=device,
)
hist = trainer.train_epochs(loader, epochs=40, use_cosine_lr=True)
trainer.ema.apply_shadow(model)
trainer.save_checkpoint(out_dir / 'checkpoints' / 'stage1_geom' / 'best.pt')
(out_dir / 'arena_checkpoints' / 'hist_stage1.json').write_text(json.dumps(hist, indent=2), encoding='utf-8')
print('STAGE1_TRAINING_DONE')
"

echo "[$(date '+%F %T')] Running Gate 0.2 & 0.3 Conformer Prior Audit (raw)..."
"$PY" -u -m lamdiff.evaluation.gate0_2_conformer_audit \
  --ckpt "$OUT_DIR/checkpoints/stage1_geom/best.pt" \
  --vocab "$OUT_DIR/tokenizer_vocab.json" \
  --geom-pt "$DATA_ROOT/geom_drugs/processed_geom_drugs_stage1_m160000.pt" \
  --tok-cache "$OUT_DIR/token_ids_cache.pt" \
  --num-samples 200 \
  --num-steps 40 \
  --temperature 0.85 \
  --unmask-strategy random \
  --remask-ratio 0.0 \
  --seed 42 \
  --out-json "$OUT_DIR/gate0_audit/gate0_2_conformer_audit_raw.json"

echo "[$(date '+%F %T')] STAGE-1 + GATE 0.2/0.3 AUDIT COMPLETED!"
