# Lab 2 Part 2 報告：Qwen3-4B Linear 層壓縮

學號：314511048

## 1. 共同設定

### 1.1 評估與壓縮率

- 模型：`Qwen/Qwen3-4B`，以 float16 載入。原始模型在 WikiText-2 test 的 PPL 為 **13.64**（`run_eval.py`，不壓縮）。
- PPL 一律使用助教提供的 `run_eval.py` / `eval_ppl_wikitext2()`，評估流程沒有修改。壓縮步驟插在 `load_model()` 之後、`eval_ppl_wikitext2()` 之前：`run_eval.py` 依 `--case N` 載入 `caseN.py` 並呼叫其 `compress()`。
- 壓縮率只計算 36 個 decoder layer 中的 7 種 Linear（`q/k/v/o_proj`、`gate/up/down_proj`），共 3633.3M 個權重；依助教說明，`lm_head` 不計入。

```
壓縮率 = 1 - 壓縮後總 bit 數 / (原始權重數 × 16)
```

每一層壓縮後的 bit 數記錄在該模組的 `_compressed_bits`，`evaluate.compression_rate()` 加總後計算。額外參數全部計入：

| 方法 | 每層 bit 數 |
|---|---|
| 對稱 group 量化 | 權重數 × b + 組數 × 16（fp16 scale） |
| 非對稱 group 量化 | 權重數 × b + 組數 × (16 + b)（scale + zero point） |
| SVD | 兩個分解矩陣各自依上面的量化方式計算 |
| 結構化剪枝 | 矩陣直接變小，不需要 mask |

### 1.2 Fake quantization

T4 不支援 2/3-bit 整數運算，因此所有量化都以 **fake quantization** 實作：權重先量化成整數，再立刻乘回 scale，以 fp16 存回模型。壓縮率依「整數權重 + scale + zero point」的表示方式計算，而不是量測 GPU 記憶體。

### 1.3 共用工具

| 檔案 | 用途 |
|---|---|
| `common.py` | 目標層列舉、`record_base()`、bit 數計算、RTN 量化 |
| `gptq.py` | GPTQ：逐層處理，下一層的輸入來自已量化的上一層；支援對稱/非對稱、MSE clipping 搜尋、act-order |
| `svd.py` | Activation-aware SVD（whitening，類似 SVD-LLM） |
| `prune.py` | MLP channel 結構化剪枝與重要性分數 |
| `sensitivity.py` | 敏感度篩選工具（使用 validation split，不是正式結果） |

校正資料：WikiText-2 **train** split 中隨機取 128 段，每段 2048 tokens（seed 0）。所有篩選與校正都不使用 test split，避免在評估資料上挑選設定。校正資料只用來量測各層的輸入統計量，**不更新任何權重的梯度，不是 fine-tuning**。

## 2. 最終結果

| Case | 要求 | 方法 | 壓縮率 | PPL |
|---|---|---|---|---|
| 1 | > 75%，PPL < 15 | GPTQ mixed precision：`q/o` 3-bit，其餘 4-bit | 75.52% | 14.33 |
| 2 | ≥ 81%，PPL < 20 | GPTQ 3-bit g128 非對稱 + clipping，`q/v` 2-bit | 81.14% | 14.47 |
| 3 | SVD ≥ 20%，整體 50%，PPL < 50 | MLP activation-aware SVD（r = 1280）+ 8-bit 分解矩陣 | 50.28%（SVD 27.27%） | 23.65 |
| 4 | 剪枝 ≥ 20%，≥ 85%，PPL < 50 | MLP channel 剪枝 28% + GPTQ 3-bit per-channel 非對稱 + clipping | 85.11%（剪枝 20.73%） | 36.25 |

![壓縮率與 PPL](figures/fig3_tradeoff.png)

## 3. Case 1

### 壓縮策略

- **方法：** GPTQ，對稱量化，group_size 128，fp16 scale。
- **位元配置：** `q_proj`、`o_proj` 用 3-bit，其餘 5 種 proj 用 4-bit。
- **選層依據：** 全部 4-bit 加上 scale 為 4.125 bit/權重，壓縮率 74.2%，不可能超過 75%；若有比例 f 的權重改用 3-bit，平均為 4.125 − f，因此需要 f > 12.5%。`q_proj + o_proj` 佔 20.8%，壓縮率 75.52%，保留約 0.5 個百分點的餘裕。

敏感度篩選：每次只把一種 proj 以 3-bit RTN 量化，其餘維持 fp16，在 validation split 的 40 段上量 PPL。

![敏感度篩選](figures/fig1_sensitivity.png)

### 結果

| 設定 | 壓縮率 | PPL |
|---|---|---|
| 全部 4-bit RTN | 74.22% | 15.92 |
| 全部 4-bit GPTQ | 74.22% | 14.03 |
| **最終：q/o 3-bit + 其餘 4-bit GPTQ** | **75.52%** | **14.33** |

### 分析

- RTN 在 4-bit 時 PPL 就已經超過 15，GPTQ 把增加量從 +2.28 降到 +0.39。差別在於 GPTQ 會用輸入統計量 H 把每一欄的量化誤差分散到還沒量化的column。
- 篩選中 `q_proj`、`o_proj`、`v_proj` 最不敏感，`gate_proj` 極度敏感（單獨 3-bit 時 PPL 49.65）。最終 GPTQ 的結果（+0.30）和篩選的方向一致。
- `q_proj` 在 3-bit 時 PPL 甚至略低於 fp16，但也不一定是說量化讓模型變好，有可能是 40 段的樣本誤差，或 Qwen3 的 `q_norm` 吸收了部分誤差。

## 4. Case 2

### 壓縮策略

- **方法：** GPTQ，非對稱量化（zero point），每組做 MSE clipping 搜尋（範圍縮放 100%～21%，取誤差最小者），group_size 128。
- **位元配置：** `q_proj`、`v_proj`（13%）用 2-bit，其餘 3-bit。
- **位元數：** 81% 對應平均 ≤ 3.04 bit；3-bit g128 非對稱為 3 + 19/128 ≈ 3.148 bit，因此需要把一部分權重降到 2-bit，平均約 3.018 bit。

### 實驗過程

![Case 2 實驗](figures/fig2_case2.png)

| 方案 | 設定 | 壓縮率 | PPL |
|---|---|---|---|
| A | 3-bit per-channel，對稱 | 81.22% | 28.31 |
| C | A，`gate_proj` 改 g128 | 81.04% | 25.62 |
| D | 3-bit per-channel，非對稱 + clipping | 81.21% | 21.77 |
| F | D + act-order，`gate_proj` g256 | 81.11% | 21.74 |
| H | 剪掉 6.6% MLP channel + 3-bit g128 非對稱 + clipping | 81.28% | 15.10 |
| **G** | **3-bit g128 非對稱 + clipping，q/v 2-bit** | **81.14%** | **14.47** |

#### 詳細說明

| 名詞 | 意思 | 每個權重的額外成本（3-bit） |
|---|---|---|
| **per-channel** | 權重矩陣的每一列（一個輸出 channel）共用一組 scale。一列的長度就是輸入維度，大多是 2560（`o_proj` 4096、`down_proj` 9728） | 對稱：16 / 2560 ≈ 0.006 bit |
| **g128 / g256**（group size） | 每一列再切成每 128（或 256）個連續權重一組，每組各有一組 scale。組越小，scale 越貼近組內的數值，誤差越小，但要存的 scale 越多 | 對稱 g128：16 / 128 = 0.125 bit；g256：0.0625 bit |
| **sym（對稱量化）** | 固定 zero point = 0，scale = 組內最大絕對值 / q_max。3-bit 的整數範圍是 [-4, 3]，scale 對齊 q_max = 3，所以 -4 幾乎用不到，8 個格點實際只用到 7 個 | 只存 scale |
| **asym（非對稱量化）** | 多存一個 zero point，把組內的 [最小值, 最大值] 對應到 0～7，8 個格點全部用上（Part 1 Q2 的做法） | 每組多一個 3-bit zero point：g128 時為 (16 + 3) / 128 ≈ 0.148 bit |
| **clipping（MSE clipping 搜尋）** | 對每一組嘗試把範圍縮小到 100%～21%（80 種比例），保留量化誤差最小的那一個，用少量 clipping 誤差換取較小的 rounding 誤差（Part 1 Q8 的做法） | 0，只是換一個 scale |
| **act-order** | GPTQ 預設依column順序逐欄量化。act-order 改成先量化「輸入能量最大」的column（依 H 對角線由大到小），讓後面的column有更多空間補償重要column的誤差 | 0，只改變量化順序 |
| **固定 group（static groups）** | 搭配 act-order 時，scale 在量化前就依原始的連續column算好，不隨誤差更新；這樣不需要額外記錄column順序 | 0 |
| **q/v 2-bit** | `q_proj`、`v_proj`（佔目標權重 13%）改用 2-bit（只有 4 個格點），省下的 bit 用來負擔其他層 g128 的 scale 成本 | 權重本身少 1 bit |
| **剪枝 6.6%（方案 H）** | 依 Case 4 的重要性分數，每個 MLP 剪掉 6.6% 的 intermediate channel（矩陣直接變小），省下的 bit 同樣用來負擔 g128 的成本 | 被剪的權重不佔空間 |

各方案的平均位元數都約在 3.01～3.04 bit 之間，也就是 81% 的門檻附近，差別在於**這些 bit 花在哪裡**：A、D、F 把 bit 幾乎全部給權重本身，scale 很粗；G、H 則把一部分 bit 換成較細的 scale。

### 分析

- **對稱 3-bit 浪費一個格點：** 對稱量化的 scale 以 q_max = 3 計算，-4 幾乎用不到，8 個格點只用了 7 個。改成非對稱並加上 clipping（A → D）使 PPL 降低 6.5。
- **per-channel 的 scale 才是主要瓶頸：** D 和 F 都卡在約 21.7；改成 group_size 128（G、H）後 PPL 降到約 14.5～15。為了負擔 g128 的 scale 成本，必須在其他地方省 bit。
- **2-bit 不敏感層優於剪枝：** G（2-bit q/v）比 H（剪枝 6.6%）好。2-bit 權重仍保留部分資訊，剪枝則讓整個 channel 消失；而 q/v 在篩選中本來就最不敏感。
- **act-order 幾乎無效：** F 只比 D 好 0.03。我們用固定 group 的實作，scale 不隨誤差更新，抵消了部分效果；而且 per-channel 的 scale 太粗才是主因。

## 5. Case 3

### 壓縮策略

- **SVD 層：** 只對 MLP（`gate/up/down_proj`，佔 74%）做 SVD，rank r = 1280。每層參數減少約 36.8%，總參數量的 SVD 壓縮率為 27.27%（≥ 20%）。
- **SVD 方法：** activation-aware（whitening）。以校正資料計算 H = XᵀX = SSᵀ，對 W·S 做 SVD 後截斷，得到 A = U√Σ、B = √Σ Vᵀ S⁻¹。誤差以「輸出誤差」而不是「權重誤差」衡量。
- **量化：** 兩個分解矩陣用 8-bit RTN（g128）。Attention 層維持 fp16。
- **為什麼選 r = 1280：** 整體需要 50% ± 0.5%，且分解矩陣的列長必須是 128 的倍數。

### 結果

壓縮率 **50.28%**、SVD 壓縮率 **27.27%**、PPL **23.65**。

### 分析

- 只做 50% 的壓縮，PPL 卻比 Case 1（75%）高很多，說明**每 1% 壓縮率的 PPL 代價，SVD 遠高於量化**。LLM 權重沒有明顯的低秩結構，奇異值衰減緩慢，截斷會丟掉大量資訊。
- 因此策略是讓 SVD 只滿足 20% 的下限附近，其餘壓縮由誤差較小的 8-bit 量化負擔，而且避開敏感的 attention 層。
- 小型測試中（隨機矩陣、輸入各維度尺度不同），whitening 的輸出誤差比普通 SVD 少約 38%；在 Qwen3-4B 上沒有做普通 SVD 的對照實驗。

## 6. Case 4

### 壓縮策略

- **剪枝：** MLP intermediate channel 的結構化剪枝，每層 9728 個 channel 保留 7004 個（剪掉 28%）。被剪掉的 channel 同時移除 `gate/up_proj` 的列和 `down_proj` 的欄，矩陣直接變小，不需要 mask。總參數量的剪枝率為 20.73%。
- **重要性分數：** channel k 的分數 = 校正資料上 `down_proj` 輸入（即 act(gate)·up）的平均絕對值 × `down_proj` 第 k 欄的 L2 norm。分數衡量這個 channel 平均寫回多少訊號到輸出，同時考慮 activation 與權重。
- **量化：** 剪枝後全部目標層用 GPTQ 3-bit per-channel、非對稱 + clipping（Case 2 的方案 D）。
- **比例推導：** 85% 對應平均 ≤ 2.4 bit；(1 − p) × 3.00625 ≤ 2.4，需要 p ≥ 20.2%（以全部目標權重計）。只剪 MLP 時，channel 比例 c 要滿足 0.74c ≥ 20.2%，即 c ≥ 27.3%，取 28%。

### 結果

壓縮率 **85.11%**、剪枝率 **20.73%**、PPL **36.25**。

### 分析

- 和 Case 2 方案 D（同樣的 3-bit 設定，不剪枝，PPL 21.77）相比，剪掉 28% 的 MLP channel 使 PPL 增加約 14.5。
- 每層剪相同的比例，實作簡單，但不同層的敏感度可能不同。依層調整剪枝比例，或改用 Case 2 G 的 g128 量化，PPL 還有改善空間。

## 7. 結論

- **壓縮率與 PPL 的取捨：** 74% → 81% 時，只要量化方法得當（G），PPL 幾乎不變（14.03 → 14.47）；但若 scale 太粗（per-channel），同樣的壓縮率 PPL 會到 21～28。決定品質的不只是平均 bit 數，還有 **bit 花在哪裡**。
- **敏感的層：** `gate_proj` 最敏感，`k_proj` 雖然只佔 2.6% 但也很敏感；`q_proj`、`v_proj`、`o_proj` 最能容忍低位元。層的大小和敏感度是兩回事。
- **方法比較：** 量化 < 剪枝 < SVD（依每 1% 壓縮率的 PPL 代價，由低到高）。在本實驗中，量化是最有效率的手段，SVD 與剪枝最好只用到題目要求的下限附近。
- **最有效的策略：** GPTQ 搭配非對稱量化、MSE clipping、適當的 group size，以及依敏感度分配位元。


## 附錄：執行方式

```bash
bash 314511048_run.sh
```

腳本會安裝 `requirements.txt`，依序執行 Case 1～4，最後只輸出各 case 的壓縮率與 PPL。完整 log 位於 `logs/`。
