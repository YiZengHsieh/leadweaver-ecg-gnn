# LeadWeaver — Missing-Lead-Tolerant Graph Neural Fusion Across ECG Leads

Reference implementation for the draft paper *"LeadWeaver: Missing-Lead-Tolerant Graph Neural Fusion
Across ECG Leads for Robust Reduced-Lead and Wearable Abnormality Detection"* (IEEE Sensors Journal
style manuscript, draft of 2026-12-13).

> 中文摘要：本 repo 實作 LeadWeaver（12 導程圖、生理先驗鄰接矩陣＋低秩可學習鄰接的混合圖、遮罩正規化、
> 共用的單導程 1-D CNN 編碼器、Chebyshev 圖卷積與先驗偏置的遮罩 GAT、遮罩注意力讀出、導程丟棄與一致性損失），
> 各種基準模型，以及 INCART、MIT-BIH、PTB-XL 上的實驗與缺導程/雜訊強健性測試。
> 本次是縮短版訓練（6 個 epoch、INCART 每筆只取前 6 分鐘），數字和草稿不同，以下列出實際結果。

## Method

* **Graph.** Nodes are the 12 standard leads. The physiological prior combines hexaxial cos² edges between
  limb leads (≤ 60°), precordial neighbours (1 and 0.5) and anatomical territories (0.5), row-normalised.
  A low-rank learned adjacency (E1 E2ᵀ, e = 8) is mixed with it by a learned gate β = σ(b). For every
  sample the operator is re-normalised over the leads that are present, so a missing lead neither sends
  nor receives messages.
* **Encoder.** One shared per-lead 1-D CNN (D = 48) plus a lead embedding; missing leads get a learned token.
* **Graph layers.** Chebyshev convolution (K = 3, L̃ = −Â) and a GAT whose attention logits are biased by
  log(Â + ε) and masked to present leads; LayerNorm residuals.
* **Readout.** Masked attention plus mean pooling, concatenated with 3 RR features (previous RR, next RR,
  previous RR / median RR) for beat-level tasks, then an MLP.
* **Training (Eq. 11).** weighted BCE on the full input + weighted BCE with random lead dropout
  (ρ ~ U(0, 0.75), at least one lead kept) + 0.5 · consistency BCE toward the stop-gradient full-lead
  prediction; Gaussian noise on a random third of the leads; AdamW with a one-cycle schedule, batch 128.

## Layout

| Path | Content |
|---|---|
| `leadweaver/graph.py` | Lead order, physiological prior, learned/hybrid adjacency, masked normalisation |
| `leadweaver/layers.py` | ChebConv, GCNConv, prior-biased masked GAT, masked readout |
| `leadweaver/models.py` | LeadWeaver, graph variants and the CNN/ResNet/BiLSTM/multi-branch baselines |
| `leadweaver/data.py` | INCART and MIT-BIH beat extraction, PTB-XL record loader |
| `leadweaver/train.py` | Loss of Eq. (11), lead dropout, noise augmentation, metrics |
| `leadweaver/robustness.py` | Lead subsets, random lead removal, additive noise, baseline wander |
| `experiments/run_all.py` | All experiments, CSVs to `results/` |
| `scripts/download_data.py` | Downloads the PhysioNet data (not stored here) |
| `tests/test_smoke.py` | Random-tensor smoke tests |

## Data (downloaded from PhysioNet's open-data mirror, not stored here)

| Dataset | Use | Notes |
|---|---|---|
| St. Petersburg INCART 12-lead arrhythmia (75 records, 257 Hz) | 12-lead beats; I01–I52 train, I53–I75 test | beats −0.375…+0.625 s → 128 samples; AAMI S/V/F = abnormal; ≤ 250 beats per class per record |
| MIT-BIH arrhythmia (44 non-paced records) | 2-lead beats; DS1 → DS2 inter-patient; zero-shot INCART → DS2 | MLII mapped to II; V1/V2/V4/V5 mapped; ≤ 300 beats per class per record |
| PTB-XL 1.0.3, first 5,000 ecg_ids, 100 Hz | 10-s 12-lead records, normal (only NORM) vs abnormal | folds 1–8 train, 9–10 test |

```bash
pip install -r requirements.txt
python scripts/download_data.py --out data --incart all --mitdb --ptbxl 5000       # full INCART: about 3 GB
python scripts/download_data.py --out data --incart all --incart-minutes 6 --mitdb --ptbxl 5000   # what was used here
python -m pytest -q tests
LEADWEAVER_DATA=data python experiments/run_all.py --epochs 40                     # paper protocol
LEADWEAVER_DATA=data python experiments/run_all.py --epochs 6 --quick              # reduced run used here
```

## Where the paper's tables come from

| Paper | File |
|---|---|
| Main INCART comparison | `results/table_incart_main.csv` |
| Lead subsets, random removal, noise, baseline wander | `results/table_incart_robustness.csv` |
| Graph and training ablation | `results/table_ablation.csv` |
| MIT-BIH inter-patient and zero-shot | `results/table_mitdb.csv` |
| PTB-XL record-level | `results/table_ptbxl.csv` |
| Learned adjacency figure | `results/learned_adjacency.npy` |

## Results of the run in this repository (CPU, 2026-12-13)

Reduced protocol: 6 epochs instead of 40, the first 6 minutes of each INCART record, `--quick`
(3 CNN baselines and 4 graph variants instead of 5 and 6). Threshold 0.5 for F1 / BAcc.

**INCART** (16,122 train / 6,707 test beats, 12 leads):

| Model | Params | AUROC | F1 | BAcc |
|---|---|---|---|---|
| LeadWeaver | 32,754 | 0.996 | 0.713 | 0.927 |
| Early-fusion CNN | 30,849 | 0.992 | 0.671 | 0.908 |
| Late-fusion CNN | 19,249 | 0.995 | 0.935 | 0.981 |
| ResNet1D | 101,761 | 0.996 | 0.634 | 0.897 |

Robustness (AUROC): with −10 dB noise on a third of the leads LeadWeaver keeps 0.995 versus 0.876
(early CNN) and 0.889 (ResNet1D), and 0.993 versus 0.971 / 0.963 under baseline wander; the late-fusion
CNN is equally robust (0.993 / 0.994). With lead I alone LeadWeaver drops to 0.888.

**MIT-BIH DS1 → DS2** (2 leads, inter-patient): LeadWeaver 0.875 AUROC, early CNN 0.898, ResNet1D 0.937;
zero-shot from INCART to DS2: LeadWeaver 0.834.

**PTB-XL**, first 5,000 records (3,717 train / 1,205 test, record level): LeadWeaver 0.913 AUROC
(limb leads 0.894, I/II/V2 0.901, lead I 0.848), early CNN 0.921 (lead I 0.792), ResNet1D 0.923 (lead I 0.812).

### What this run does and does not support

* The graph model is **robust to heavily corrupted or missing leads**: it degrades much less than the
  early-fusion CNN and ResNet1D under strong noise, and on PTB-XL with a single lead it stays ahead of both.
* The draft's claim that LeadWeaver is the **best overall** is **not reproduced**: on INCART beats every
  model is near the ceiling (AUROC ≥ 0.99, the RR features carry much of the signal), the simple
  late-fusion CNN has the best F1/BAcc, and on MIT-BIH DS2 and full-lead PTB-XL the CNN baselines are
  slightly better.
* **Graph ablation shows no benefit** from the hybrid graph over identity or the fixed physiological
  graph at this training length, and removing lead dropout or noise augmentation improves full-lead F1.
  These rows should be rerun with the full 40-epoch protocol before any ablation claim is written.

## Honest notes and limitations

* Reduced training (6 epochs) and truncated INCART records; numbers will change with the full protocol.
* Single seed; no confidence intervals.
* Baselines are re-implementations from the papers' descriptions, not the original authors' code.
* F1/BAcc use a fixed 0.5 threshold; no threshold tuning on validation data.
* No wearable-device recordings were used; "wearable" lead sets are simulated by masking leads.
* Literature results quoted in the draft are not recomputed here.

## Citation

Draft manuscript, not yet submitted. Please do not cite these numbers as published results.
