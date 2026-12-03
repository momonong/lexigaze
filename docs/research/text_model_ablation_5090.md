# LexiGaze 文字模型消融與 RTX 5090 特徵重算

2026-12-03（Asia/Taipei） · Phase 3 · L0 測量效度

在訓練時同時排除測試讀者和測試文本，加入 GPT‑2 驚奇度後，OneStop 與 GECO L2 的讀者等權 Spearman 分別增加 **0.00638**、**0.00612**。兩個語料的文本等權尺度也提高。再加入詞首預測熵後，OneStop 仍有小幅增益，GECO L2 的兩種等權區間都涵蓋零。資料支持驚奇度輔助預測正值閱讀時間，熵的增益依語料而異。

可以直接查閱[完整結果與信賴區間](../../output/overnight-20261203/text/text_ablation_metrics.csv)、[逐折分母](../../output/overnight-20261203/text/text_ablation_folds.csv)、[正式 GPU 收據](../../output/overnight-20261203/text/amp_deterministic/gpu_extraction.json)和[Ridge 重載驗證](../../output/overnight-20261203/text/ridge_checkpoint_replay.json)。特徵分塊、折模型與逐列折外預測在原研究環境保存。

## 結果

### Spearman ρ

A 為 `log1p` 字長，B 加英語 Zipf 詞頻，C 再加 GPT‑2 驚奇度，D 再加 GPT‑2 詞首次詞預測熵。表中差值以後者減前者計算，區間為成對群集 bootstrap 95% CI。

| 語料與等權單位 | A | B | C | D | B−A | C−B | D−C |
|---|---:|---:|---:|---:|---:|---:|---:|
| OneStop 讀者（180） | 0.24586 | 0.26600 | 0.27238 | 0.27494 | +0.02015 [0.01791, 0.02241] | +0.00638 [0.00530, 0.00751] | +0.00256 [0.00194, 0.00316] |
| OneStop 文章（30） | 0.52155 | 0.55558 | 0.56784 | 0.57513 | +0.03403 [0.02693, 0.04077] | +0.01225 [0.00883, 0.01567] | +0.00729 [0.00527, 0.00934] |
| GECO L2 讀者（19） | 0.27645 | 0.28425 | 0.29036 | 0.29042 | +0.00780 [0.00488, 0.01069] | +0.00612 [0.00366, 0.00859] | +0.00006 [−0.00020, 0.00031] |
| GECO L2 試讀段（588） | 0.45274 | 0.46631 | 0.47622 | 0.47652 | +0.01356 [0.01169, 0.01545] | +0.00992 [0.00809, 0.01168] | +0.00029 [−0.00009, 0.00067] |

### Pearson r

| 語料與等權單位 | A | B | C | D | B−A | C−B | D−C |
|---|---:|---:|---:|---:|---:|---:|---:|
| OneStop 讀者 | 0.24952 | 0.27249 | 0.28098 | 0.28330 | +0.02297 [0.02017, 0.02583] | +0.00849 [0.00727, 0.00970] | +0.00232 [0.00169, 0.00296] |
| OneStop 文章 | 0.52471 | 0.55865 | 0.57324 | 0.57940 | +0.03394 [0.02506, 0.04287] | +0.01459 [0.01077, 0.01824] | +0.00616 [0.00439, 0.00791] |
| GECO L2 讀者 | 0.28169 | 0.28646 | 0.29565 | 0.29569 | +0.00477 [0.00245, 0.00713] | +0.00919 [0.00638, 0.01208] | +0.00004 [−0.00023, 0.00029] |
| GECO L2 試讀段 | 0.47813 | 0.48546 | 0.49832 | 0.49845 | +0.00733 [0.00583, 0.00878] | +0.01285 [0.01086, 0.01483] | +0.00014 [−0.00011, 0.00038] |

`text_ablation_metrics.csv` 和 `text_ablation_summary.json` 含四個模型各自的 95% CI、相鄰差值的 95% CI 及每個指標的分母。森林圖可依 `metric=spearman`、`contrast∈{B-A,C-B,D-C}` 篩選，使用 `estimate`、`ci_low`、`ci_high` 繪圖。

## 樣本與切分

| 語料 | 來源範圍列 | 排除語境第一詞 | 排除其餘無效或 ≤0 的 TRT | OOF 共用評估列 | 全部顯示詞位 | 有正 TRT 的評估詞位 |
|---|---:|---:|---:|---:|---:|---:|
| OneStop | 583,051 | 4,859 | 206,749 | 371,443 | 20,788 | 20,537 |
| GECO L2 | 534,154 | 5,566 | 169,268 | 359,320 | 56,411 | 55,363 |

- OneStop 取 ordinary reading 中未預覽問題、非練習、第一次閱讀的 Advanced 原文。顯示序列沿用既有完整 `IA_ID`/詞目 hash 身分，173 個顯示語境全部歸屬 30 篇文章。測試折以文章為單位。
- GECO L2 取 19 名雙語讀者閱讀的英語材料，依 `PART:TRIAL` 劃分 588 個試讀段並按原始數字順序分成 5 個相鄰區塊。9 人閱讀英語 PART 1/2，10 人閱讀英語 PART 3/4。第一次以不分層的讀者折執行，遇到讀者折 4、文本折 0 的空交集即中止。正式讀者折從原始檔只讀 `PP_NR` 和 `PART` 做覆蓋分層，在各層按 seed 的雜湊排序輪配。兩次執行均保留，原始 TRT 與評估分母沒有改變。
- 兩語料彼此獨立擬合，各有 5 組讀者折和 5 組文本折。第 `(i,j)` 格測試交集取讀者折 `i` **且** 文本折 `j`，訓練取讀者折非 `i` **且** 文本折非 `j`。僅中一軸的列在該格排除。每個唯一路徑的合格列都有一次 OOF，逐格檢查 reader、text、document 交集均為空。OneStop 用 seed 20261203 與 20261204 固定讀者、文章折。
- 所有模型以原始正值 TRT 的 `log1p(ms)` 為標的，使用 alpha=1 的 Ridge 與訓練格的均值及標準差。字長為既有規則在 NFKC normalization 後的字母數字個數加 `log1p`，詞頻使用 `wordfreq` 3.1.1 的 English Zipf（去前後標點、casefold、裁至 [0,8]）。

| 語料 | 非空且可評分格 | 每格訓練列 | 每格測試列 | 每格可評分讀者 | 每格可評分文本 |
|---|---:|---:|---:|---:|---:|
| OneStop | 25/25 | 225,139–247,861 | 12,090–18,902 | 36 | 6 |
| GECO L2 | 25/25 | 216,608–248,034 | 7,109–17,132 | 1–4 | 117–118 |

讀者等權先在每個讀者的 OOF 列計算相關係數，再對讀者取平均。文本等權先在每個詞位對有資料的讀者平均 `log1p(TRT)` 及各自的 OOF 預測，每個詞位等權計算文本相關，再平均各文本。Spearman 使用平均同分秩。兩種權重分別抽取原數量的群集並允許重複，以所有模型共用的 10,000 次重抽樣產生百分位區間。這些區間以固定 OOF 預測為條件，單次重抽只沿指定單軸，因此未估計跨兩軸依賴、重訓或更換折所帶來的完整不確定性。GECO 的文本區間限於同一小說的試讀段，也受相鄰段落依賴影響。每格可評分表示至少有一個可計算相關的群集，GECO 的個別測試格只有一位讀者時，不能用來單獨支持跨讀者推論。

## GPT‑2 特徵與驗證

- 本地 `gpt2` revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`，完整精度 `model.safetensors` 的 SHA‑256 是 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`。正式收據也附 config、tokenizer、tokenizer config、每份輸入及特徵的 digest。未重新下載模型。`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 及 `local_files_only=True` 皆啟用。
- 顯示詞序列以 GPT‑2 fast tokenizer 搭配 `add_prefix_space=True` 和 `word_ids()` 對齊次詞。每個語境由 BOS 起算，目標次詞的分佈取前一個位置的因果 logits。
- 驚奇度是單字各次詞 `−log p(t | 左側前綴)` 相加，以 nats 計。詞首預測熵使用第一個次詞前的完整詞彙分佈 `−Σ p log p`，以 nats 計。單字內後續已出現的次詞可以影響該詞的驚奇度，但不會進入它的詞首熵。第一詞仍有 BOS 特徵以滿足對齊，沿用歷史比較的分母，統一排除於 A–D TRT 評估。
- 每個語境獨立重置。在 GPT‑2 1024 位置內一次評分，超過容量時使用左側 256 次詞重疊續接、從新窗口局部 position 重計，每個目標只使用一次。目前真實資料最長 221／176 次詞，沒有實際跨窗口的語境。受控窗口測試確認 40 個長序列目標皆恰好一次，另有 checkpoint 測試覆蓋斷點重投影。
- GPU smoke 改變未來後綴與當前目標，正式 BF16 的共同前綴及右 padding 最大差皆為 `4.77e−7` nats，在目標改變以前的詞首熵差為 `0`。每份輸入／權重／萃取器／seed／batch 的一致性由 checkpoint manifest 驗證，成功批次原子落盤。
- OOM 時先縮小視窗 batch，再縮小單窗的 logits chunk 至 1。兩種遞減路徑由注入 OOM 的受控測試走完整分支，並驗證未漏或重複 token。斷點測試注入中止並跑過部分／全數重用，同一個特徵 gzip 的 hash 保持一致。正式全量執行沒有 OOM，也沒有用到恢復分支。
- 正式 deterministic BF16 與首次 BF16 在 77,199 個詞位的兩種特徵皆逐值相同。對 FP32 的字位平均絕對差，OneStop 驚奇度／熵為 0.01186／0.00838 nats，GECO L2 為 0.01198／0.00803 nats。全組相關或相鄰差值的最大精度差為 `6.58e−5`，下游以正式 BF16 結果計算。

## 本機執行收據

原生 Windows、Python 3.11.9、NumPy 2.4.6、Pandas 3.0.5、SciPy 1.17.1、tokenizers 0.22.2、Transformers 5.14.1、PyTorch 2.13.0+cu130、CUDA 13.0、NVIDIA 581.57、RTX 5090 Laptop GPU 24,463 MiB。正式執行以 SDPA 及 CUDA BF16 autocast 做 GPT‑2 transformer，權重、輸出 head、log-softmax 和熵的計算使用 FP32，TF32 關閉。呼叫端 `PYTHONHASHSEED=20261203`，Python、NumPy、Torch 與全部 CUDA seeds 設為 20261203，`CUBLAS_WORKSPACE_CONFIG=:4096:8`，開啟 PyTorch deterministic algorithms。

| 作業 | 外層啟動／結束 UTC（2026-12-02） | Python 計時 |
|---|---|---:|
| 原始來源準備、CPU | 約 20:06:41.744 至 20:07:13.278（由完成收據的檔案 UTC 與 wall time 回推） | 31.53 s |
| FP32 GPU 數值對照 | 20:08:32.348724 至 20:08:48.551291 | 14.05 s |
| 首次 BF16 GPU | 20:09:53.087344 至 20:10:07.614955 | 12.68 s |
| 正式 deterministic BF16 GPU | 20:13:21.393256 至 20:13:36.195069 | 12.86 s |
| BF16/FP32 交叉擬合及 bootstrap、CPU | 20:14:34.342891 至 20:15:31.303794 | 50.09 s |
| Ridge 逐格擬合與保存、CPU | 20:21:47.821923 至 20:22:40.891531 | 46.28 s |
| Ridge 逐格重載與重新評估、CPU | 20:22:40.898294 至 20:23:23.121966 | 36.34 s |

正式 GPU 起跑時顯卡空餘 4,453 MiB。打分批次的 PyTorch allocated／reserved 峰值分別為 661,723,648／775,946,240 bytes（631.07／740.00 MiB）。OneStop 與 GECO L2 有 173／588 個 GPU 窗口、26,834／75,241 目標次詞、15／49 批，GPU 打分與每批同步的實測合計約 0.54／1.50 s，整個流程時間含 import、fingerprint、模型載入及特徵輸出。batch 最多 12 個視窗，logits 每次最多 192 位置。每項原始輸出含 GPU 裝置、精度、UTC、記憶體、實際指令、來源 hash 和重試紀錄。

Ridge 每語料、精度和測試交集原子保存一份 NPZ，每份包含 A–D 的訓練均值／標準差、係數、截距和 alpha。重載先檢查資料／詞位／模型精度、分割規則和程式的 SHA‑256，然後檢查逐格 train/test mask、參數 digest、形狀與有限性。初跑保存 100 格（兩語料 × 兩精度 × 25 格），獨立重跑全數重載。`ridge_checkpoint_replay.json` 確認首次正式、保存、重載三次的逐格 CSV、指標 CSV 和兩份 OOF gzip 逐位元相同，56 筆結果及區間相等。另以受控測試驗證變更身份或係數時會拒絕重載。

### 來源與可複跑入口

從本專案根目錄啟用相容的 Python。閱讀結果只需倉庫中的彙總。重新訓練或萃取時，由執行主機提供授權語料、研究 adapter 與固定的 GPT-2 快照。

原實驗在隔離工作目錄進行，逐詞 TRT 和讀者列留在原資料環境。以下為實驗用的固定資料指紋。

| 來源 | SHA‑256 |
|---|---|
| `data/onestop/raw/ia_Paragraph_ordinary.csv.zip` | `8883478946ee52381e7057683c9e84dc69fcea9054acc34f0c900463a6b546e9` |
| 本機解壓後的 OneStop CSV | `7f6ddd9c9f0d2e94b179b33da7afa0f9d939ae8473d473f0c20721ecc609169b` |
| `data/geco/L2ReadingData.csv` | `cd551640cfd122b5e360d70c12998798125e7485c6deb900bc71b8e591c59b87` |

原資料與分析 adapter 的版本為 93d845d4d7dc8d3e900e8533bf92e6401e338ca1。以下六個檔案以該版本及 SHA-256 核對，由當次 Python 程序的 PYTHONPATH 載入。

| 研究 checkout 檔案 | 實際檔案 SHA‑256 |
|---|---|
| `scripts/prepare_onestop_confirmation.py` | `72d5587b1ce94d3c1042d63cbe45610e24bd9f1601e1b9fe921d9814660a2502` |
| `scripts/run_onestop_text_model_confirmation.py` | `7ae5f67fedad62c4481375f2ccb444c12ec4a5847eede485da344303bca1638c` |
| `scripts/run_geco_l2_text_model_experiment.py` | `c361ae6596ab4b02438f65ed6ab1de91903db7b08edecd4a527531db29e6fe24` |
| `scripts/run_provo_text_model_experiment.py` | `80a74a42138b9b506c9a752bf476d482ab199d441ddea216389d054db9b50c2f` |
| `core/cognition/generalization.py` | `53d33f9a753e2190cff4473d1cb16ae8332dd9482ba844b1b5fc07b6ca7abe11` |
| `core/cognition/pipeline.py` | `e20aa14935bfc9e6d588ed5b73eb47218242c9b715c2872819b455f770d5986c` |

以下為 PowerShell 範例。LEXIGAZE_CORPUS_ROOT 指向含 onestop 與 geco 的資料目錄，LEXIGAZE_TEXT_ADAPTER 指向表列版本的研究 adapter，LEXIGAZE_GPT2_SNAPSHOT 指向 607a30d783dfa663caf39e06633721c8d4cfcd7e 的本機快照。LEXIGAZE_TEXT_RUN 指向備有既有 AMP／FP32 特徵的實驗目錄。

```powershell
$corpusRoot = (Resolve-Path -LiteralPath $env:LEXIGAZE_CORPUS_ROOT -ErrorAction Stop).Path
$deliveryRoot = (Get-Location).Path
$phase3Root = (Resolve-Path -LiteralPath $env:LEXIGAZE_TEXT_RUN -ErrorAction Stop).Path
$phase3Scripts = Join-Path $deliveryRoot 'scripts'
$phase3Run = $phase3Root
$phase3Replay = Join-Path $phase3Root 'replay'
$gpt2Snapshot = (Resolve-Path -LiteralPath $env:LEXIGAZE_GPT2_SNAPSHOT -ErrorAction Stop).Path
$env:PYTHONPATH = (Resolve-Path -LiteralPath $env:LEXIGAZE_TEXT_ADAPTER -ErrorAction Stop).Path
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONHASHSEED = '20261203'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'

# 獨立輸出目錄重做資料和正式 BF16 GPU 萃取
python -B -u -X utf8 (Join-Path $phase3Scripts 'prepare_text_ablation_5090.py') --data-root $corpusRoot --run-dir $phase3Replay
$env:CUDA_VISIBLE_DEVICES = '0'
python -B -u -X utf8 (Join-Path $phase3Scripts 'extract_text_features_5090.py') --snapshot $gpt2Snapshot --run-dir (Join-Path $phase3Replay 'amp_deterministic') --prepared-dir $phase3Replay --precision bfloat16 --batch-size 12 --logits-chunk 192 --overlap 256 --seed 20261203

# CPU 擬合使用同一份公開語料和既有的精度對照收據
$env:CUDA_VISIBLE_DEVICES = '-1'
python -B -u -X utf8 (Join-Path $phase3Scripts 'evaluate_text_ablation_5090.py') --prepared-dir $phase3Replay --amp-dir (Join-Path $phase3Replay 'amp_deterministic') --first-amp-dir (Join-Path $phase3Run 'amp') --fp32-dir $phase3Run --output-dir $phase3Replay --bootstrap-samples 10000
python -B -u -X utf8 (Join-Path $phase3Scripts 'verify_text_ablation_5090.py') --run-dir $phase3Replay
python -B -u -X utf8 (Join-Path $phase3Scripts 'test_text_ablation_5090.py') -v
```

重啟正式 GPU 萃取時，在 GPU 可用的 shell 以相同 seed、路徑和參數重新執行萃取命令。已完成的原始 batch 有一致性檢查及原子保存。原始 FP32 指令由 `run/gpu_extraction.log`、`run/gpu_extraction.json` 及 `run/fp32_reference_source` 保存，歷次正式或對照執行各自使用不同 checkpoint。

重新評估 Ridge 而沿用已保存的 100 格，從上面的 CPU 環境執行下方命令。指定原作業的 `--fold-checkpoints-dir` 及新的報告輸出路徑可保留兩次結果。若前次中途停止，可用原輸出路徑繼續，已完成且身份相符的格會被保留。

```powershell
$phase3Reload = Join-Path $phase3Root 'replay_from_checkpoints'
$savedRidge = $phase3Replay
$ridgeCheckpoints = Join-Path $savedRidge 'fold_checkpoints'
python -B -u -X utf8 (Join-Path $phase3Scripts 'evaluate_text_ablation_5090.py') --prepared-dir $phase3Run --amp-dir (Join-Path $phase3Run 'amp_deterministic') --first-amp-dir (Join-Path $phase3Run 'amp') --fp32-dir $phase3Run --output-dir $phase3Reload --fold-checkpoints-dir $ridgeCheckpoints --bootstrap-samples 10000
python -B -u -X utf8 (Join-Path $phase3Scripts 'verify_ridge_checkpoint_replay_5090.py') --baseline $phase3Run --checkpoint-save $savedRidge --checkpoint-replay $phase3Reload --receipt (Join-Path $phase3Reload 'ridge_checkpoint_replay.json')
```

### 逐項檢查

| 彙總檔案（相對於 `output/overnight-20261203/text`） | 證據 |
|---|---|
| `text_ablation_metrics.csv`、`text_ablation_summary.json` | A–D、兩個相關係數、兩種等權及全部相鄰差值與區間 |
| `text_ablation_folds.csv` | 兩語料各 25 格、訓練／測試／排除列、可評分讀者、文本與詞位分母 |
| `amp_deterministic/gpu_extraction.json`、`gpu_extraction.log` | 正式 BF16 GPU 收據與日誌 |
| `prepared.json`、`evaluation.log` | 來源準備與正式 CPU 擬合收據 |
| `initial_evaluation/evaluation.log` | 初次 GECO 無資料交集的硬停止 |
| 本機模型目錄下的 `fold_checkpoints/`、彙總目錄的 `ridge_checkpoint_replay.json` | 逐語料、精度和交集的 Ridge 參數、實際保存／重載、統計與 OOF 一致性收據 |
| `recovery_tests_checkpointed.log`、`verification_full.log` | 4 個受控測試通過。以 SciPy 重算 56 個相關量／差值及成對區間，重驗輸入列一致、雙軸切分、50 格與結果 digest |

## 可主張的範圍

本次把 GPT‑2 文字先驗與自然閱讀的正值 TRT 對照，為 L0 的文字預測基線補上真實 GPU 萃取、雙軸 holdout 和統計可重現性。TRT 數值受跳讀與觀測程序影響，目前結果限於合格正值停留，以這兩個先前已分析過的語料及平均效應估計為界。模型預訓練是否見過評估文字未知，未見讀者／文本描述的是監督 Ridge 擬合的分割。對未見小說、作答正確率、讀者能力、眼動可靠性、選擇性融合、提示效益或學習效果的驗證屬不同研究端點。

最小後續步驟是把這個基線凍結後，以既有合格 gaze、相同折分和客觀作答資料評估是否存在增量證據。本次交付到 TRT 的文字基線為止。
