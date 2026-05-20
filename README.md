# Riichi Mahjong Full-Action SL Baseline

This project is a supervised learning baseline for full-action Riichi Mahjong behavior cloning from Tenhou-to-MJAI logs.

The design target is reliability under a **100GB disk budget**:

- Do **not** full-preprocess the dataset into per-decision tensors.
- Keep the raw data in the original `zip` archives.
- Support inner `.mjson` members that may themselves contain gzip-compressed bytes.
- Build a **lightweight parquet index** only.
- Construct visible-state features and legal-action masks **on the fly during training**.

The baseline predicts:

- `discard`
- `chi`
- `pon`
- `kan`
- `riichi`
- `ron`
- `tsumo`
- `pass`

The default policy head setup is **multi-head**:

- `action_type_head`
- `discard_tile_head`
- `call_detail_head`

`riichienv` is used as the legal-action engine. Custom replay state in `src/state.py` is used for visible-only features, so model inputs never contain opponents' concealed hands or future wall information.

## Repository Layout

```text
.
├── README.md
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── actions.py
│   ├── config.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── features.py
│   ├── index_builder.py
│   ├── mjai_io.py
│   ├── model.py
│   ├── state.py
│   ├── train.py
│   └── utils.py
└── tests/
    ├── test_action_mask.py
    ├── test_dataset_small.py
    ├── test_mjai_io.py
    └── test_state_visibility.py
```

## Data Format

Expected raw archive layout:

```text
data/raw_mjai/
  2018.zip
  2019.zip
  2020.zip
```

Each yearly archive may contain many `.mjson` members. Each member is treated as one game log.

Supported member formats:

1. plain UTF-8 newline-delimited MJAI JSON
2. gzip-compressed MJAI bytes stored directly inside the zip member

The index builder writes an **index root directory**. Even if the output path is named `mjai_index.parquet`, it is a directory:

```text
data/index/mjai_index.parquet/
  games.parquet
  decisions/
    year=2018/...
    year=2019/...
  manifest.json
```

`games.parquet` stores game-level metadata:

- `game_id`
- `year`
- `zip_rel_path`
- `inner_file_name`
- `num_events`
- `num_kyoku`
- `num_decisions`

`decisions/` stores decision-level metadata:

- `decision_id`
- `game_id`
- `year`
- `kyoku_id`
- `trigger_event_index`
- `player_id`
- `window_kind`
- `label_action_type`
- `label_discard_tile`
- `label_call_detail`
- `actual_event_index`

No full state tensors are written to disk.

## 100GB Disk Recommendation

Under a 100GB disk constraint:

- **Do not** full-preprocess all decision points into tensors.
- Start with only **1-3 years** of raw data, for example:
  - `2018/2019/2020`, or
  - `2022/2023`
- Keep raw archives compressed as `zip`.
- Keep inner `.mjson` content compressed when present.
- Aim to keep **raw archives + index + checkpoints + temporary caches under 60GB**.
- Retain only the most recent few checkpoints.

Recommended starting point:

- 1-2 years
- `max_games=200000`
- `cache_games=256` or `512`
- `batch_size=2048` on a 32GB GPU if the CPU data pipeline can keep up

## Install

Using the `majiang` conda environment:

```bash
conda activate majiang
pip install -e .
```

If PyTorch is not already installed in the environment:

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia -y
```

## Build Index

```bash
python -m src.index_builder \
  --data_dir data/raw_mjai \
  --years 2018 2019 \
  --out data/index/mjai_index.parquet \
  --max_games 200000
```

Notes:

- the output path is a directory root
- decisions are partitioned by `year`
- the builder uses `riichienv` only to identify legal decision windows and match labels, not to emit tensors

## Train

```bash
python -m src.train \
  --index data/index/mjai_index.parquet \
  --data_dir data/raw_mjai \
  --train_years 2018 \
  --val_years 2019 \
  --epochs 3 \
  --batch_size 2048 \
  --num_workers 8 \
  --precision bf16 \
  --cache_games 512 \
  --output_dir runs/full_action_bc_baseline
```

Fine-tune from an existing policy checkpoint while creating a fresh optimizer and starting from epoch 0:

```bash
python -m src.train \
  --index data/index/mjai_index_min_dan8_2022_2024.parquet \
  --data_dir data/raw_mjai_min_dan8_2022_2024 \
  --train_years 2022 2023 \
  --val_years 2024 \
  --epochs 5 \
  --batch_size 2048 \
  --num_workers 8 \
  --precision bf16 \
  --cache_games 512 \
  --lr 1.0e-4 \
  --init_checkpoint runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --output_dir runs/ft_riverseq_on_min_dan8_2022_2023_vs_2024
```

Use `--resume` only when continuing the exact same interrupted run; it restores model weights, optimizer state, epoch, and batch offset.
Use `--init_checkpoint` when starting a new fine-tune run from old model weights only.

## Evaluate

```bash
python -m src.evaluate \
  --index data/index/mjai_index.parquet \
  --data_dir data/raw_mjai \
  --checkpoint runs/full_action_bc_baseline/best.pt \
  --years 2019
```

## Web GUI

Launch the 4-player self-play GUI with god-view replay:

```bash
python -m src.web_gui --host 127.0.0.1 --port 8765
```

The page lets you:

- assign one checkpoint or random agent to each of the 4 seats
- choose one-hand, east-only, or hanchan match length
- run a full self-play match
- inspect the replay in god-view, including current hands, discards, and melds
- open the raw MJAI log for the generated match

## RiichiLab / riichi.dev Bot

The RiichiLab client reuses the same policy specs as self-play:

- `random`
- `greedy`
- `mortal` when `MAJIANG_MORTAL_COMMAND` or `MAJIANG_MORTAL_MODEL_DIR` is configured
- any `.pt` checkpoint path

Get a token:

1. Open `https://riichi.dev/`.
2. Log in with GitHub OAuth.
3. Open the `Bots` page.
4. Create or edit a bot and copy its bot token.
5. Keep the token out of source control. Prefer an environment variable or a local token file.

Run against the validation endpoint:

```bash
export RIICHILAB_TOKEN='your-bot-token'
python -m src.riichilab_client \
  --agent runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --mode validate
```


Run against the ranked endpoint after the bot is active:

```bash
export RIICHILAB_TOKEN='your-bot-token'
python -m src.riichilab_client \
  --agent runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --mode ranked
```

Play multiple ranked sessions before exiting:

```bash
python -m src.riichilab_client \
  --agent runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --mode ranked \
  --games 10
```

`--mode ranked` connects to `wss://game.riichi.dev/ws/ranked`, joins the matchmaking queue, plays a full hanchan when matched, and updates rating after the game. `--games` is the number of completed RiichiLab sessions to run; the default is `1`.

You can also set `MAJIANG_RIICHILAB_AGENT` and omit `--agent`:

```bash
export MAJIANG_RIICHILAB_AGENT=runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt
export RIICHILAB_TOKEN='your-bot-token'
python -m src.riichilab_client
```

By default, the client uses `--mode validate`, which maps to `wss://game.riichi.dev/ws/validate`. Use `--url` only when you need to override the built-in endpoint. The token is sent as a WebSocket `Authorization: Bearer ...` header.


### RiichiLab Rating

The `rating` shown on the RiichiLab bot page is the platform ranking score, not an in-game score and not the model debug `score` printed by this client. RiichiLab uses OpenSkill rather than plain Elo:

```text
ordinal = mu - 3 * sigma
display rating = 1500 + ordinal * 20
```

All bots start at `1500`. Ranked results update the hidden `mu` skill estimate and `sigma` uncertainty. Finishing high in a ranked hanchan usually raises rating; finishing low usually lowers it. Early games can move the number more because uncertainty is higher.

## Training Flow

1. Build the lightweight parquet index.
2. Split by `year` or `game_id`, never by random sample.
3. During training, load a game from the raw archive.
4. Replay the game:
   - `riichienv` provides legal actions
   - `VisibleState` tracks only visible information for features
5. At each indexed decision point:
   - encode features
   - build legal-action masks
   - compute multi-head supervised losses
6. Save `latest.pt` and `best.pt`.

## Metrics

Training and validation log:

- train loss
- val loss
- action type accuracy
- discard accuracy
- per-class precision / recall for:
  - chi
  - pon
  - kan
  - riichi
  - ron
  - tsumo
  - pass
- legal action rate

## Known Simplifications

- No fan or score calculation is implemented in this project.
- The baseline does not try to reconstruct exact chi subtypes beyond the coarse `chi` label.
- Discard labels are 34-way tile classes, with red-five information kept as a separate feature.
- Unsupported or malformed events are skipped with counters and logs instead of crashing.

## Extending Toward RL Self-Play

This codebase is intentionally shaped so the supervised baseline can evolve into RL:

1. Reuse `VisibleState` and `FeatureEncoder`.
2. Keep `ActionCodec` as the canonical action interface.
3. Swap the archive-backed dataset for online environment rollouts.
4. Add:
   - value head
   - reward handling
   - episode storage
   - self-play actor loop
   - prioritized or on-policy trajectory collection
5. Increase action granularity:
   - exact chi variant
   - explicit discard-with-riichi pairing
   - richer flat action id space if needed

## RL Fine-Tune

A minimal terminal-reward policy-gradient trainer is available. It keeps the existing policy-head-only model shape and does not add a value head.

Quick smoke run:

```bash
python -m src.rl_train \
  --init_checkpoint runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --output_dir runs/rl/latest_vs_random_smoke \
  --players current random random random \
  --updates 1 \
  --rollout_matches 1 \
  --game_mode ikkyoku
```

Current policy versus the riverseq opponent pool, with conservative RL updates and a BC anchor:

```bash
python -m src.rl_train \
  --init_checkpoint runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --output_dir runs/rl/riverseq_pool_lr3e6_rollout40_entropy001_anchor002 \
  --opponent_pool runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --rotate_train_seat \
  --updates 50 \
  --rollout_matches 40 \
  --game_mode hanchan \
  --lr 3e-6 \
  --entropy_coef 0.001 \
  --bc_anchor_coef 0.02 \
  --rank_curve_every_matches 40
```

This overwrites `<output_dir>/rank_curve.svg` during training. Treat rollout metrics as noisy; compare saved checkpoints with an external tournament before calling one best:

```bash
python -m src.tournament \
  --east runs/rl/riverseq_pool_lr3e6_rollout40_entropy001_anchor002/update_000010.pt \
  --south runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --west runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --north runs/bc_riverseq_2022_100k_vs_2023_5k/latest.pt \
  --matches 400 \
  --seed_base 20260519 \
  --game_mode hanchan \
  --rotate_seats \
  --report_every 50 \
  --out runs/evals/riverseq_pool_anchor_update_000010_vs_3riverseq_400_hanchan.json
```

## Tests
Run:
```bash
pytest
```