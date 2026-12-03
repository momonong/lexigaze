# WebEye 多行 gaze-to-word 驗證｜2026-12-03

固定的 WebEye 三位驗證讀者中，因果 Transformer 在 29,282 筆有效作者參考標籤上答對 8,513 筆，逐讀者等權平均為 **29.26%**，比最近詞中心高 **5.29 個百分點**。兩種 duration filter 在三個種子都比共同的 Transformer 基底低。Zipf 加入相同的 duration filter 後，與共享 duration 的差距為 **−0.004 至 +0.051 個百分點**。這輪支持保留純因果 Transformer 作為後續 L0 測量比較基準，對詞頻 duration 的增益則沒有穩定證據。

## 固定資料與評分

沿用 WebEye `Freq_sentences` 的 16 / 3 / 3 讀者切分和 2026-10-09 payload 的公開 legacy/current 候選聯集。只開啟 train 與 validation 的 predictors/reference，以及歷史 duration audit 的公開 occurrence 查表。候選來源和所有輸入內容均被既有 SHA-256 鎖定。Test 保持封存。

| 切分 | Requested | 有效參考 | 候選可表示 | 不可表示 | 參考缺失 |
|---|---:|---:|---:|---:|---:|
| Train | 160,422 | 151,480 | 151,255 | 225 | 8,942 |
| Validation | 32,392 | 29,282 | 29,243 | 39 | 3,110 |

訓練每 epoch 有 149,510 筆 webcam 有效且可表示的監督目標。其餘 1,745 筆可表示但 webcam 無效，保留時間序列與分母紀錄，遮蔽監督 loss。驗證主要分母包含所有 29,282 筆有效作者參考，棄答及 39 筆無法表示均計失敗。預測須與作者 position 和 NFC 正規化、trim 後的逐字字串都一致。Macro 對三位讀者各給三分之一權重，pooled 對每筆有效參考等權。Seed 17 固定為主要報表，29 和 43 作跨初始化敏感度。所有模型取固定第三個 epoch，未用驗證結果選擇或調參。

## 驗證結果

下表採 seed 17 的初次登錄結果。神經前向使用 CUDA，最近中心、HMM 及停留濾波使用 CPU 解碼。全 CUDA 解碼的對照緊接在下一節。棄答格式為有效參考內 / 全 requested。有效參考中有預測的筆數等於 29,282 減去前一個數字。

| 方法 | 正確 / 有效參考 | Pooled | 讀者等權 Macro | 棄答 |
|---|---:|---:|---:|---:|
| 最近詞中心 | 7,530 / 29,282 | 25.72% | 23.97% | 522 / 1,139 |
| 對稱幾何 HMM | 7,261 / 29,282 | 24.80% | 23.09% | 619 / 1,716 |
| 因果 Transformer | 8,513 / 29,282 | 29.07% | **29.26%** | 955 / 2,022 |
| 因果 Transformer ＋共享 duration | 8,238 / 29,282 | 28.13% | 28.58% | 1,032 / 2,146 |
| 因果 Transformer ＋Zipf duration | 8,237 / 29,282 | 28.13% | 28.57% | 1,029 / 2,143 |

| 方法 | 讀者 1（6,731） | 讀者 2（10,091） | 讀者 3（12,460） |
|---|---:|---:|---:|
| 最近詞中心 | 1,028（15.27%） | 2,368（23.47%） | 4,134（33.18%） |
| 對稱幾何 HMM | 981（14.57%） | 2,287（22.66%） | 3,993（32.05%） |
| 因果 Transformer | 1,896（28.17%） | 3,450（34.19%） | 3,167（25.42%） |
| 因果 Transformer ＋共享 duration | 1,962（29.15%） | 3,297（32.67%） | 2,979（23.91%） |
| 因果 Transformer ＋Zipf duration | 1,964（29.18%） | 3,288（32.58%） | 2,985（23.96%） |

| Seed | 因果 Transformer Macro | 共享 duration Macro | Zipf duration Macro | Zipf 減共享（百分點） |
|---|---:|---:|---:|---:|
| 17 | 29.2581% | 28.5766% | 28.5729% | −0.0038 |
| 29 | 30.3618% | 30.1389% | 30.1899% | +0.0509 |
| 43 | 29.7027% | 29.3188% | 29.3697% | +0.0509 |

三個初始化重複使用同一批驗證讀者。Seed 17 的 Transformer gain 主要來自讀者 1 與 2，讀者 3 仍由最近詞中心勝出。數值屬小樣本驗證，無跨讀者族群或跨文章泛化結論。

## 全 CUDA 解碼與 HMM 同分複核

相同的 seed 17 checkpoint、公開詞框與 train-only 先驗在 CUDA:0 完整重播兩次，兩次取得相同分數。每輪涵蓋全部 32,392 筆。下表的 pooled 分母為 29,282，macro 對相同三位讀者等權。[初次 CUDA 收據](../../output/overnight-20261203/webeye/cuda-decode-01/cuda_decode_parity.json)與[複核收據及混淆矩陣](../../output/overnight-20261203/webeye/cuda-decode-02/cuda_decode_parity.json)

| CUDA 解碼方法 | 正確筆數 | Pooled | 讀者等權 Macro | 與 CPU 嚴格標籤不同／32,392 |
|---|---:|---:|---:|---:|
| 最近詞中心 | 7,530 | 25.72% | 23.97% | 0 |
| HMM | 7,309 | 24.96% | 23.28% | 157 |
| 因果 Transformer | 8,513 | 29.07% | 29.26% | 0 |
| Transformer ＋共享停留 | 8,238 | 28.13% | 28.58% | 0 |
| Transformer ＋Zipf 停留 | 8,237 | 28.13% | 28.57% | 0 |

HMM 的 157 筆差異全都發生在同一公開詞位置上。兩個不同嚴格標籤共用相同的詞框集合。有有效參考的差異共 149 筆，兩個裝置的棄答與不可表示案例逐筆一致。只看模型分數，GPU 的兩標籤完全同分，CPU 分差介於 6.94 × 10⁻¹⁸ 和 5.55 × 10⁻¹⁷。複核把排序移到正規化前，仍得到相同的 157 筆。GPU 比 CPU 多判對的 48 筆可歸於同分選標籤。跨行誤判在兩者都是 15,505 筆。兩輪腳本在寫完收據後回傳 exit code 2，表示逐筆嚴格一致檢查有差異。[原始執行記錄](../../output/overnight-20261203/webeye/cuda-decode-02/run.log)

兩次 GPU 區間分別為 UTC 20:36:06.160–20:36:14.429 及 20:37:39.947–20:37:47.524（2026-12-02）。各輪的 PyTorch allocated／reserved 峰值均為 144.00／220.00 MiB，整卡採樣能源約 0.09732／0.08930 Wh。兩輪均按原定批次完成。三項附加測試涵蓋因果序列切段、停留時間推進與 OOM 縮批重播。[計算資源](../../output/overnight-20261203/compute-resources.json)與[測試結果](../../output/overnight-20261203/webeye/cuda-decoder-tests.log)

## 混淆與錯誤

| 方法 | 跨行 | 同行跳詞錯誤 | 同行相鄰錯誤 | 同一 occurrence 的嚴格標籤不符 | 支援標籤卻棄答 | 不可表示的參考 |
|---|---:|---:|---:|---:|---:|---:|
| 最近詞中心 | 15,306 | 387 | 5,407 | 92 | 521 | 39 |
| 對稱幾何 HMM | 15,505 | 393 | 5,321 | 145 | 618 | 39 |
| 因果 Transformer | 14,481 | 233 | 4,751 | 311 | 954 | 39 |
| 因果 Transformer ＋共享 duration | 14,392 | 364 | 4,926 | 292 | 1,031 | 39 |
| 因果 Transformer ＋Zipf duration | 14,415 | 359 | 4,910 | 294 | 1,028 | 39 |

跨行與同行跳詞是同一捕捉瞬間的預測位置對參考位置分類。跳詞指同一行中位置相差至少兩個公開 occurrence。各列錯誤加總等於該模型的全部有效參考失敗。棄答中有一筆同時屬於不可表示，表中列入後者。

完整的 `line_confusion` 以參考行為列、預測行或棄答為欄，包含所有 32,392 筆。另有 `event_confusion`，只比較時鐘連續且同 trial 的相鄰捕捉，列為參考位置變化、欄為預測位置變化，含同一 occurrence、同列相鄰、同列跳詞、跨行及不可解析。兩矩陣與 250 ms 內首次辨識的成功與失敗分母皆存於 `webeye_evaluation.json`。參考標籤轉換的延遲是取樣診斷，尚無真實眼跳或回讀事件校驗。

沒有獨立空白或非詞 gold。依 webcam 座標和公開 bbox，可觀察到 4,087 筆落在公開字框之間、4,916 筆落在公開詞版面之外、1,139 筆 webcam 無效。前兩類分別有 3,890 和 3,850 筆有效的作者詞標籤，可分層報詞標籤一致率。字框之間，Transformer 為 948/3,890，Zipf 為 945/3,890。框外，Transformer 為 1,589/3,850，Zipf 為 1,519/3,850。這些是 sensor-side geometry 分層與公開版面近似。

## 方法與作用範圍

- **最近詞中心**直接以 webcam XY 到公開候選詞中心的 Euclidean 距離選最近詞。Webcam 無效時棄答。**HMM** 使用相同幾何來源、150/120 px 的對稱二維 Gaussian emission，以及具非零底值的對稱距離轉移，逐步向前濾波。
- **Transformer** 對目前和最多過去 31 筆 webcam XY、confidence、capture delta 及 validity 編碼，候選 scorer 只用公開幾何，搭配固定的幾何 emission residual。模型有 11,072 個參數、hidden size 32、一層、兩個 attention heads、dropout 0。前處理均值與標準差由 train predictors 擬合。重疊的因果 context 跨 32 筆運算區塊保留，trial／時鐘中斷或超過 100 ms gap 重設。相同 strict label 的來源 alias 用概率加總。
- **共享 duration 與 Zipf duration**逐 seed 讀同一 Transformer checkpoint、同一 sensor logits、同一幾何轉移與同一 age state。25 ms age bins 到 2,000 ms，加 overflow，依相鄰 age bin 插值。詞內 alias 共用 occurrence age，age 初始採相同的廣泛分布。缺 webcam 觀測時使用平坦 likelihood 傳遞 state，當筆棄答。Zipf 只改前一 occurrence 的 departure hazard。離開後的目標分配及當下的 sensor likelihood 都沒有 Zipf 輸入。OOV 或公開文字來源衝突的 occurrence 使用全域 effect。
- **Duration 參數**只用 train 中 11,144 個左右有界、唯一 public occurrence 的作者參考訪視，以 interval-censored lognormal likelihood 擬合。共享 log-median intercept 4.769319（約 117.84 ms），尺度 1.186594。固定這兩者後才擬合公開 Zipf 的 slope −0.145965，中心為 5.0。平均 train interval NLL 由 2.58552 變為 2.57236。該 JSON 參數 checkpoint 讀回完全一致，正式 validation 使用重載參數。

本輪實現參考規格的有界因果編碼、公開 alias、age/survival 濾波和 train-only interval likelihood。以凍結神經基底搭配獨立 prior fit，檢驗詞頻經由 departure 路徑的增量。完整端到端 TBPTT、hidden-16 duration head、字長、直接 lexical emission／free-lexical 對照、shuffle、auxiliary gradient、校準指標與獨立 latency gate 留在參考規格。對 duration 是否值得部署、作用路徑是否優於自由連接、停留與理解或學習效果，這次結果都不足以下結論。

## 重現與資源

原生 Windows，CUDA:0 NVIDIA GeForce RTX 5090 Laptop GPU，driver 581.57，Python 3.11.9，PyTorch 2.13.0+cu130，CUDA 13.0，NumPy 2.4.6，SciPy 1.17.1。Transformer 訓練及 validation 前向均執行 CUDA BF16 autocast、FP32 參數與 loss。每 seed 使用 AdamW（lr 0.001、weight decay 0.01、clip 1.0），effective batch 128，3 epochs、129 個實際 updates、448,530 次可用監督呈現。每 seed 實際修改 weights，並重載核對 logits bitwise 一致。三次正式訓練均無 OOM。

| 階段 | UTC 2026-12-02 起迄 | 牆鐘 | 峰值 allocated / reserved |
|---|---|---:|---:|
| Train seed 17 | 20:07:35.580–20:07:37.877 | 2.297 s | 78.81 / 100.00 MiB |
| Train seed 29 | 20:07:37.890–20:07:39.401 | 1.511 s | 78.81 / 100.00 MiB |
| Train seed 43 | 20:07:39.414–20:07:40.955 | 1.541 s | 78.81 / 100.00 MiB |
| Validation Transformer 前向（含 CUDA 初始化） | 20:11:46.635–20:11:49.211 | 2.576 s | 38.32 / 60.00 MiB |

以上顯存是 PyTorch process allocation peak。CPU 合併最近中心與 HMM 為 1.063 s。Train-only prior 擬合含本機資料讀取為 1.751 s。Seed 17 的共享／Zipf duration CPU filter 各為 2.396 s 及 2.406 s，兩者共用已量測的同一次 CUDA 前向。精確的其餘分段、命令、輸入、checkpoint SHA-256 與組態列在收據中。

9 項本輪測試與 20 項既有 WebEye 測試通過。測試包含改寫全部驗證參考標籤，而各模型的輸出仍相同，也包含變更未來輸入而先前 logits 保持不變。受控 CUDA OOM 在同一 effective batch 的第二個 microbatch 注入，實測清除部分梯度、縮批 2→1、重播整個 batch。重播與直接 microbatch=1 的 checkpoint SHA-256 及各權重完全相同。正式 run 的 microbatch 128 無須縮批。

在專案根目錄，使用本機相容 CUDA/PyTorch 的 Python，將 LEXIGAZE_WEBEYE_DATA 設為此次獲授權的兩個資料包所在目錄，並提供新輸出目錄。兩個 config 檔和 Python 腳本位於 `scripts/`。

```powershell
$WebEyeSource = (Resolve-Path -LiteralPath $env:LEXIGAZE_WEBEYE_DATA -ErrorAction Stop).Path
$WebEyePayload = "$WebEyeSource/webeye_correction_v1/20261009-001/payload"
$WebEyeLexical = "$WebEyeSource/webeye_duration_audit_v1/train-20261012-001/delivery-results/public-occurrence-features.json"
$WebEyeNew = 'output/models/webeye_replay_20261203'
python -X utf8 -u scripts/webeye_gpu_20261203.py --payload $WebEyePayload --config scripts/webeye_gpu_20261203_config.json --out "$WebEyeNew/train"
python -X utf8 -u scripts/webeye_eval_20261203.py --payload $WebEyePayload --lexical $WebEyeLexical --training "$WebEyeNew/train" --config scripts/webeye_eval_20261203_config.json --out "$WebEyeNew/eval"
python -X utf8 -u scripts/webeye_cuda_decode_20261203.py --payload $WebEyePayload --lexical $WebEyeLexical --training "$WebEyeNew/train" --evaluation "$WebEyeNew/eval" --out "$WebEyeNew/cuda-decode"
```

正式封存的 [驗證與混淆矩陣](../../output/overnight-20261203/webeye/webeye_evaluation.json)、[四模型繪圖資料](../../output/overnight-20261203/webeye/webeye_model_metrics.csv)、[訓練收據](../../output/overnight-20261203/webeye/training.json) 和 [duration 參數](../../output/overnight-20261203/webeye/duration-prior-train-only.json) 均可由專案根目錄找到。三個含 optimizer state 的 PyTorch checkpoint 在訓練主機保存，版本列於公開訓練收據。原始執行記錄另保存在[收據目錄](../../output/overnight-20261203/webeye)。持久化結果使用彙總計數與讀者序號。

## North Star

North-Star level 為 **L0 measurement validity**。本輪推進固定讀者切分、完整分母與可重現的 gaze-to-word sensing 比較。證據涵蓋作者參考標籤的一致率與錯誤分布。配對的共享 duration 對照顯示 Zipf 在本輪的增量小且方向不一。GPU 為正式神經訓練及 matched inference 所需，且已實跑。最小後續研究步驟是先在獨立保留的驗證資源核對跨行失配與讀者異質性，再決定是否投入完整 lexical 機制對照。Test 解封需另外決策。
