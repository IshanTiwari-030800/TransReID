# Knowledge distillation: ViT-B/12 and ViT-B/8 ReID teachers → randomly initialised deformable ViT-B/8

For each dataset, the ViT-Base/12 and the ViT-Base/8 trained on that dataset are each distilled into a **randomly
initialised** deformable ViT-Base with 8×8 patches, with two KD recipes (soft-label and hard-label). Each distilled
student is then fine-tuned on the same dataset without the teacher:

```text
ViT-B/12 and ViT-B/8 trained ReID checkpoints (frozen)
        ↓
Market-1501 ──→ Deformable ViT 8×8 + {soft KD | hard KD} ──→ fine-tune ──→ kd_runs/market1501/<method>_<teacher>[_ft]/
VeRi-776    ──→ Deformable ViT 8×8 + {soft KD | hard KD} ──→ fine-tune ──→ kd_runs/veri776/<method>_<teacher>[_ft]/
VeRi-Wild   ──→ Deformable ViT 8×8 + {soft KD | hard KD} ──→ fine-tune ──→ kd_runs/veriwild/<method>_<teacher>[_ft]/
```

3 datasets × 2 teachers × 2 recipes = 12 KD runs, plus 12 fine-tuning runs. A no-KD baseline (`baseline.yml`) is
kept as an optional reference.

| Dataset    | Teacher | Teacher config                      | Teacher weights (`/mnt/data/ishant/TransReID/logs/…`) | Teacher mAP / R1 |
|------------|---------|-------------------------------------|---------------------------------------------------|------------------|
| Market-1501| P12     | `configs/Market/vit_base_p12.yml`   | `market_vit_base_p12/transformer_best.pth`        | 88.4 / 95.2      |
| Market-1501| P8      | `configs/Market/vit_base_p8.yml`    | `market_vit_base_p8/transformer_best.pth`         | 88.2 / 95.2      |
| VeRi-776   | P12     | `configs/VeRi/vit_base_p12.yml`     | `veri_vit_base_p12/transformer_best.pth`          | 79.4 / 96.7      |
| VeRi-776   | P8      | `configs/VeRi/vit_base_p8.yml`      | `veri_vit_base_p8/transformer_best.pth`           | 80.0 / 96.9      |
| VeRi-Wild  | P12     | `configs/VeriWild/vit_base_p12.yml` | `veriwild_vit_base_p12_ddp2/transformer_best.pth` | 80.7 / 91.7      |
| VeRi-Wild  | P8      | `configs/VeriWild/vit_base_p8.yml`  | `veriwild_vit_base_p8_ddp2/transformer_best.pth`  | training (76.5 / 90.4 at epoch 60) |

All teachers are ImageNet-initialised ViT-Bases trained for 100 epochs (`KD.TEACHER.EPOCHS: 100`). The teacher is
chosen per run by `slurm/kd/submit.sh`; the KD configs leave `KD.TEACHER.CONFIG`/`WEIGHT` empty so a run without one
fails instead of silently using a default. Every run re-evaluates its teacher before training
(`KD.TEACHER.EVAL_AT_START`) and logs the checkpoint's sha256, so a wrong or corrupted teacher shows up in the first
minutes of `train_log.txt` and `metrics.jsonl`. When a `checkpoint_latest.pth` sits next to the teacher weights, the
run also refuses to start until that checkpoint has reached `KD.TEACHER.EPOCHS`, so a KD run queued behind a
teacher that is still training can't distil a half-trained one.

## Layout

| Path | What |
|---|---|
| `model/backbones/deformable_vit.py` | Deformable ViT-B/8 student (`deformable_vit_base_patch8_TransReID`) |
| `kd/teacher.py` | Rebuilds the teacher from its own yml, loads its weights strictly, freezes it |
| `kd/losses.py` | ID + triplet (`ReIDLoss`), soft-KD KL, hard-KD cross-entropy (plus the unused DINO pieces) |
| `kd/methods.py` | The recipes behind one interface: `NoKD`, `SoftKD`, `HardKD`; `describe_loss` (formula logged to W&B) |
| `processor/kd_processor.py` | Training loop: AMP, DDP, grad clipping, eval, best/latest/resume checkpoints, W&B |
| `train_kd.py` | Entry point (KD and fine-tuning) |
| `configs/KD/<Market,VeRi,VeriWild>/<soft_kd,hard_kd,finetune,baseline>.yml` | One config per recipe |
| `slurm/kd/submit.sh`, `slurm/kd/train_kd.sh` | Slurm submission (teacher table, chained resume jobs, fine-tune job, GPU pinning) |
| `kd_runs/<market1501,veri776,veriwild>/<soft_kd,hard_kd>_<p12,p8>[_ft]/` | Run outputs |
| `kd_runs/market1501/p16_teacher/` | Earlier Market runs with the ViT-B/16 teacher (soft KD, DINO KD, and their fine-tunes) |

Each run directory holds `train_log.txt`, `metrics.jsonl` (teacher + every student evaluation), `config.yaml`
(the fully merged config, so the run can be reproduced with `--config_file` alone), `slurm_<job>.log/.err`, and the
checkpoints `transformer_best.pth`, `transformer_latest.pth` (student ReID weights, loadable by `test.py`) and
`checkpoint_latest.pth` (full state for resuming). The `.pth` files are git-ignored: each is 350 MB–1 GB, over
GitHub's 100 MB limit. Everything else is meant to be committed.

## Student: deformable ViT-B/8

A plain ViT-Base (12 blocks, 768-d, 12 heads, CLS token, absolute position embeddings, TransReID's BNNeck head)
with 8×8 patches, where every block's self-attention is replaced by DAT-style deformable attention
([Xia et al., CVPR 2022](https://arxiv.org/abs/2201.00520)):

1. a reference grid is laid over the token map, `MODEL.DEFORM.DOWNSAMPLE` (2) times coarser;
2. an offset network (depthwise 5×5 conv → LayerNorm → GELU → 1×1 conv) reads the queries and predicts a 2-D offset per
   reference point, separately for each of `MODEL.DEFORM.GROUPS` (4) channel groups, bounded by tanh to
   ±`MODEL.DEFORM.OFFSET_RANGE` (2) reference cells;
3. features are bilinearly sampled at reference + offset; keys and values are projected from the samples, plus the
   CLS token.

Every token is a query, so the output keeps the token layout and the TransReID head is unchanged. Each query attends
to 1 + 16×8 = 129 keys on Market (256×128 input, 32×16 tokens) and 1 + 16×16 = 257 on VeRi/VeRi-Wild (256×256, 32×32
tokens), instead of 513 / 1025. The last offset conv is zero-initialised, so training starts from uniform-grid sampling
(2×2 average pooling of the tokens) and learns where to look.

Departures from DAT: DAT is a 4-stage hierarchy that alternates local-window and deformable attention, and adds a
relative position bias. This model stays single-stage so it is a drop-in TransReID backbone, and relies on the
absolute position embeddings instead of the bias. `MODEL.DEFORM.BLOCKS` can restrict deformable attention to
some blocks; the rest then use full attention.

Random initialisation: `MODEL.PRETRAIN_CHOICE: 'scratch'`. Nothing is loaded; weights use the ViT
initialisation (truncated normal 0.02).

## Shared training recipe

Within a dataset, the KD and baseline configs share everything outside the `KD` block: the student, the data pipeline
(TransReID's augmentation, P×K = 32×4 identity sampling), ID + soft-margin triplet losses with BNNeck, and the solver.
The solver is set up for a ViT trained from scratch (the teachers' SGD recipe assumes ImageNet initialisation):
AdamW, weight decay 0.05 (none on biases, norms, position embeddings and the CLS token), linear warmup then cosine,
gradient clipping at 3.0, AMP, seed 1234.

| Dataset   | Epochs | Warmup | Batch (global)      | LR     | Eval every |
|-----------|--------|--------|---------------------|--------|------------|
| Market    | 200    | 10     | 128 (1 GPU)         | 2.5e-4 | 10 epochs  |
| VeRi-776  | 120    | 10     | 128 (1 GPU)         | 2.5e-4 | 10 epochs  |
| VeRi-Wild | 60     | 5      | 256 (2 GPUs × 128)  | 3.5e-4 | 5 epochs   |

The epoch counts give Market (13k images) about 18.6k iterations, VeRi (38k) about 35k and VeRi-Wild (278k) about 57k.
The learning rate scales with the square root of the batch size.

## Recipe 1: soft KD (`KD.METHOD: soft`)

[Hinton et al. 2015](https://arxiv.org/abs/1503.02531). The teacher and student share the training identities, so the
student's ID classifier is distilled directly from the teacher's:

    L = L_ID + L_triplet + KD.SOFT.WEIGHT · T² · KL( softmax(z_t / T) ‖ softmax(z_s / T) )

with T = `KD.SOFT.TEMPERATURE` = 4 and weight 1. Teacher and student see the same augmented image. The log also
tracks student/teacher top-1 agreement and the teacher's batch accuracy.

## Recipe 2: hard KD (`KD.METHOD: hard`)

Hard-label distillation as in DeiT ([Touvron et al. 2021](https://arxiv.org/abs/2012.12877)), without a separate
distillation token: the teacher's argmax identity is used as a second label for the student's ID classifier,
alongside the ground truth:

    L = L_ID + L_triplet + KD.HARD.WEIGHT · CE( z_s, argmax z_t )

with weight 1 (DeiT's ½ · CE(y) + ½ · CE(y_t), scaled by 2). Teacher and student see the same augmented image. The
log tracks the same student/teacher top-1 agreement and teacher batch accuracy as soft KD. Where the teacher's
argmax equals the ground truth, the term is a second copy of the ID loss; it only carries information on images
the teacher gets wrong (or identifies as a different identity) under augmentation, so `kd/teacher_acc` shows how
much of the batch the term actually changes.

## Fine-tuning after KD (`configs/KD/<dataset>/finetune.yml`)

`MODEL.PRETRAIN_CHOICE: 'finetune'` loads a whole trained checkpoint (backbone, BNNeck and classifier) from
`MODEL.PRETRAIN_PATH`, here the KD run's `transformer_best.pth`. Training then continues on ID + triplet loss alone
(`KD.METHOD: none`, no teacher), with the same data pipeline and optimiser at a tenth of the KD learning rate:

| Dataset   | Epochs | Warmup | Batch (global)      | LR     | Eval every |
|-----------|--------|--------|---------------------|--------|------------|
| Market    | 60     | 5      | 128 (1 GPU)         | 2.5e-5 | 5 epochs   |
| VeRi-776  | 40     | 5      | 128 (1 GPU)         | 2.5e-5 | 5 epochs   |
| VeRi-Wild | 20     | 2      | 256 (2 GPUs × 128)  | 3.5e-5 | 5 epochs   |

`slurm/kd/submit.sh` with `FINETUNE=1` queues it behind the KD chain (`afterok`), into `<KD run dir>_ft/`.

## Weights & Biases

Project `transreid-kd`. Runs are named `<dataset>_<method>_<teacher>` (e.g. `veri776_hard_kd_p8`) and
`<…>_ft` for the fine-tunes, and tagged with the dataset, `kd_<method>`, `teacher_vit_base_<p12|p8>` and, on
fine-tunes, `finetune` and `distilled_<method>`. Each run records:

- the loss: `loss_formula` (also the run's notes and a summary field), e.g.
  `L = 1*CE(student, y) + 1*Triplet(f_student) + 1*16*KL(softmax(z_t/4) || softmax(z_s/4))`, and `loss_terms`, the
  weight, loss and input of each term, in the run config;
- every `LOG_PERIOD` iterations: `train/loss` (the total) and its terms `train/id_loss`, `train/triplet_loss` and
  `train/kd_loss` (unweighted ID and triplet, weighted KD), plus `kd/soft_kl` or `kd/hard_ce`,
  `kd/top1_agreement`, `kd/teacher_acc`, `train/acc`, `train/grad_norm` and `train/lr`;
- every evaluation: `eval/mAP`, `eval/rank1/5/10`; at the start, `teacher/mAP` and `teacher/rank1`; at the end,
  `best/mAP` and `best/epoch`;
- the full merged config.

## DINO KD (not in the current experiments)

`KD.METHOD: dino` (DINO-style distillation to k-means prototypes of the teacher's features, with Sinkhorn-Knopp
targets and KoLeo) is still implemented in `kd/methods.py` and `kd/losses.py`, but its configs were removed when the
experiment plan moved to soft and hard KD. Its 200-epoch Market run with the ViT-B/16 teacher reached 31.4 mAP
(soft KD: 37.5) and is kept under `kd_runs/market1501/p16_teacher/dino_kd/`.

## Measured speed (MI300X)

With the ViT-B/16 teacher (earlier smoke tests and the full Market runs):

| Run | s / batch | Peak mem / GPU | Full run (incl. eval) |
|---|---|---|---|
| Market, 1 GPU (baseline / soft) | 0.43 / 0.47 | 28 GB | ~2.5–3 h |
| VeRi-776, 1 GPU (soft) | ~1.0 | 53 GB | ~9–10 h |
| VeRi-Wild, 2 GPUs | ~1.3 | 54 GB | ~21–22 h |

The ViT-B/12 and especially ViT-B/8 teachers cost more per step (the B/8 teacher's forward pass sees 4× the tokens
of the B/16). `slurm/kd/submit.sh` chains 1 / 2 / 3 jobs of 24 h for Market / VeRi / VeRi-Wild, which covers the
B/8 teacher's runs with margin; a job that starts after its run has finished exits immediately.

## Running

```bash
# One run = a chain of 24 h jobs that resume from checkpoint_latest.pth. FINETUNE=1 adds the fine-tune job.
FINETUNE=1 slurm/kd/submit.sh market   soft_kd p12
FINETUNE=1 slurm/kd/submit.sh market   soft_kd p8
FINETUNE=1 slurm/kd/submit.sh market   hard_kd p12
FINETUNE=1 slurm/kd/submit.sh market   hard_kd p8
# ... the same for veri and veriwild (veriwild runs 2-GPU DDP)

# Wait for another job first, e.g. the last job of a teacher's training chain
AFTER=afterany:1710 FINETUNE=1 slurm/kd/submit.sh veriwild soft_kd p8

slurm/kd/submit.sh market baseline       # optional no-KD reference, same for veri / veriwild

# Interactive / custom (any config key can be overridden on the command line)
srun --gres=gpu:1 --cpus-per-task=16 --mem=64G --partition=debug \
     bash slurm/kd/train_kd.sh configs/KD/Market/soft_kd.yml KD.TEACHER.CONFIG configs/Market/vit_base_p8.yml \
     KD.TEACHER.WEIGHT /mnt/data/ishant/TransReID/logs/market_vit_base_p8/transformer_best.pth KD.SOFT.TEMPERATURE 2.0

# Evaluate a trained student
python test.py --config_file configs/KD/Market/soft_kd.yml TEST.WEIGHT kd_runs/market1501/soft_kd_p8_ft/transformer_best.pth
```

## Reproducibility

- `config.yaml` in each run directory is the complete merged config. The log records the git commit
  (flagging uncommitted changes) and the teacher checkpoint's sha256.
- Seeds are fixed (`SOLVER.SEED`, offset by rank under DDP so ranks draw different augmentations). Resuming restores
  the model, KD state, optimizer, AMP scaler and all RNG states, so an interrupted run continues
  the same way.
- GPU training is not bitwise deterministic: `grid_sample`'s backward pass and some MIOpen kernels use atomics.
  Expect run-to-run differences in the last digit of mAP.
