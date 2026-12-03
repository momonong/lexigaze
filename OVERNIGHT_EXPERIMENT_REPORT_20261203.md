# LexiGaze 本機 GPU 實驗報告

2026 年 12 月 3 日，臺北時間。**因果 Transformer 在 WebEye 多行詞定位的正確率為 29.07%，作者原始標註為 20.90%。加入詞頻停留時間後降至 28.13%。** 在獨立的閱讀時間任務中，GPT‑2 詞驚奇度在 OneStop 和 GECO L2 都帶來小幅預測增益。所有訓練、萃取與驗證都使用本機資料。

歷次 OZ、WebEye、自有校正、文字模型與客觀作答的發展可從[跨版本實驗總覽](REPORT.md)追溯。

## 證據與重現入口

| 想查的內容 | 文件或收據 |
|---|---|
| 題目疑點、修訂狀態及獨立審查條件 | [十題稽核與兩題修訂狀態](docs/research/overnight-item-review-20261203.json) |
| 作答前 T、P、Q 的可用欄位與時間界線 | [預測結構驗證器](scripts/verify_prediction_schema.py) |
| 四種詞定位方法、逐讀者分數與錯誤類別 | [WebEye 實驗](docs/research/webeye_gpu_evaluation_20261203.md) |
| 文字特徵 A–D 的相關、信賴區間與折分 | [兩語料 Ridge 消融](docs/research/text_model_ablation_5090.md) |
| 圖中歷史 OZ 與 WebEye 基準的分母 | [參考分數與來源](output/overnight-20261203/reference-baselines.json) |
| 本機功率量測與製圖方式 | [板卡採樣程式](scripts/overnight_gpu_telemetry.py)與[研究圖表程式](scripts/plot_overnight_experiments.py) |
| 隨倉庫提供的程式、結果、圖表與版本 | [檔案清單與 SHA‑256](output/overnight-20261203/artifact-manifest.json) |

## 題庫與預測欄位

10 月稽核在十道示例題中指出兩道理解題需要修訂。一題可能接受多種合理解釋，另一題可能讓讀者靠常識猜中。兩題均已擬定候選修訂，等待有語境與無語境的獨立盲審。完成的人審數為 **0**。[公開修訂狀態與盲審判準](docs/research/overnight-item-review-20261203.json)

夜間 v1 的 T 使用已可用的閱讀文字與目標詞位，P 只允許首題前已取得、與題目獨立的讀者資料，Q 只接納符合身份、時間與品質條件的眼動。眼動缺漏或不符條件時逐筆回到同一個 P 輸入。六項針對性測試涵蓋時間、跨欄洩漏及回退。既有閱讀工作區的 20 項測試通過，另以原生程式產生一筆合成匯出，涵蓋四個閱讀區段、十筆鎖答及一筆「不知道」。這筆資料的首題前界線之後仍有三個閱讀區段，說明事後的眼動不可作為該次預測輸入。[驗證器](scripts/verify_prediction_schema.py)與[回歸案例](scripts/test_verify_prediction_schema.py)

## WebEye 多行逐詞結果

預先指定 seed 17，全部方法使用相同的 3 位驗證讀者。正確需同時符合作者的詞位置與正規化字串。以下給出全部有效列與讀者等權兩種算法。

| 方法 | 判對／29,282 | 全部列正確率 | 讀者等權正確率 |
|---|---:|---:|---:|
| 作者 webcam 原始詞標註 | 6,119 | 20.90% | 19.70% |
| 最近詞中心 | 7,530 | 25.72% | 23.97% |
| HMM，CPU 解碼 | 7,261 | 24.80% | 23.09% |
| HMM，CUDA 解碼 | 7,309 | 24.96% | 23.28% |
| 因果 Transformer | **8,513** | **29.07%** | **29.26%** |
| Transformer 加共享停留時間 | 8,238 | 28.13% | 28.58% |
| Transformer 加 Zipf 停留時間 | 8,237 | 28.13% | 28.57% |

因果 Transformer 比原始標註多判對 2,394 筆，提升 8.18 個百分點。加入 Zipf 停留時間後，較單用 Transformer 少判對 276 筆，也比共享停留時間少一筆。另兩個 seed 也都是單用 Transformer 的讀者等權分數較高。現有結果支持保留單用 Transformer 作為此驗證集的參考方法。遇到空白時，資料僅能辨認公開版面上的間隙，沒有獨立的人眼空白真值。[完整錯誤計數與混淆矩陣](output/overnight-20261203/webeye/webeye_evaluation.json)

同一份 seed 17 權重另在 RTX 5090 上完整解碼兩次。最近詞中心、Transformer、共享停留與 Zipf 停留的 32,392 筆輸出逐筆與 CPU 解碼一致。HMM 在 157 筆重疊詞框上選到同一版面詞位置的另一個嚴格標籤，其中 149 筆有有效參考。CPU 的候選分差至多 5.55 × 10⁻¹⁷，CUDA 分數完全相同。兩次 CUDA 都判對 7,309 筆。差額來自浮點同分處理，沒有新增定位資訊。下圖 HMM 採初次登錄的 CPU 解碼值。[CUDA 複核與完整混淆矩陣](output/overnight-20261203/webeye/cuda-decode-02/cuda_decode_parity.json)

![OZ 行定位與 WebEye 逐詞定位的驗證誤差，依任務分開顯示](figures/oz_vs_webeye_error_ceiling.png)

OZ 歷史實驗在 19,815 筆合格注視中判對 19,676 筆文字行。同一行內的錯詞仍可能得到正確行分數。圖中比較的是兩種任務各自觀察到的誤差，OZ 的 99.30% 不能當作 WebEye 詞定位的精度上限。[歷史分母與來源](output/overnight-20261203/reference-baselines.json)

## 文字特徵對總閱讀時間的增量

每筆列都由同時留出該讀者及該文本的模型預測。下表先對每位讀者計算 Spearman ρ，再對讀者等權平均，括號為固定折外預測下 10,000 次配對群集 bootstrap 的 95% 區間。

| 新加入的特徵 | OneStop Δρ（180 位讀者） | GECO L2 Δρ（19 位讀者） |
|---|---:|---:|
| 字長加上詞頻，B − A | +0.02015（+0.01791 至 +0.02241） | +0.00780（+0.00488 至 +0.01069） |
| 再加驚奇度，C − B | +0.00638（+0.00530 至 +0.00751） | +0.00612（+0.00366 至 +0.00859） |
| 再加預測熵，D − C | +0.00256（+0.00194 至 +0.00316） | +0.00006（−0.00020 至 +0.00031） |

兩語料中，詞頻的增益均大於另外兩項特徵。驚奇度在兩者均有小幅增益，熵的額外增益只在 OneStop 的區間完全高於零。GECO 的文章折來自同一本小說的連續區塊，推論範圍限於這份語料。全表另報文本等權結果、Pearson r 與個別模型的區間。[全部 56 列估計](output/overnight-20261203/text/text_ablation_metrics.csv)

![OneStop 與 GECO L2 的詞頻、驚奇度與熵增量，依讀者及文本等權呈現](figures/text_feature_delta_rho.png)

## 評估設計

**WebEye。** 多行訓練集有 160,422 筆樣本，其中 151,480 筆有參考詞，151,255 筆可由公開候選詞表表示。扣除 webcam 訊號無效的時點，149,510 筆為每個 epoch 提供監督。驗證的主要分母是全部 29,282 筆有效參考詞，包含候選表無法表示的 39 筆。以 17、29、43 三個 seed 各跑三個 epoch，每個 seed 有 129 次 AdamW 更新。三組最終 checkpoint 重新載入後，在固定輸入上的 logits 與儲存前逐位元相同。[訓練收據](output/overnight-20261203/webeye/training.json)

**閱讀時間。** OneStop 保留 180 位讀者、30 篇文章的 371,443 筆資料。GECO L2 保留 19 位讀者、588 個文本單位的 359,320 筆。以相同的本機 GPT‑2 快照重新萃取 77,199 個顯示詞位置的特徵。Transformer 使用 BF16 autocast，輸出層、log-softmax 與熵使用 FP32。另保留一次完整 FP32 萃取供精度比對。Ridge 以固定的字長、詞頻、驚奇度、熵依序加入模型，讀者與文本各有五折。

每個語料各有 25 個讀者折與文本折的交集，所有符合條件的列恰好取得一次折外預測。GECO 的 9 位讀者閱讀第 1、2 部英語文本，另 10 位閱讀第 3、4 部。初始任意讀者折在部分文本區塊沒有觀測，依原始檔案的讀者與部分編號分層後，25 格皆有資料。折分過程未讀取 TRT 數值。重算 50 格的分母、56 個相關與差值、112 個信賴區間端點，與正式輸出的最大數值差為 3.4 × 10⁻¹⁶ 以內。[獨立核對收據](output/overnight-20261203/text-verification.json)

**研究範圍。** 本次位於 L0 測量效度。題目稽核能找出需要人審的歧義。WebEye 結果衡量樣本與作者詞標註的一致程度，文字模型預測正值總閱讀時間。個人程度、提示效益與延遲保留需要各自的受試者結果與研究設計。

## GPU 時間、顯存與能源

實際硬體為 RTX 5090 Laptop（24,463 MiB），driver 581.57，PyTorch 2.13.0+cu130。功耗以 `nvidia-smi` 每秒讀取整張板卡的瞬時瓦數，再對各區間做梯形積分。表中的 Wh 涵蓋同卡其他 Windows 程序。短至幾秒的工作只有少量採樣點，無法精確拆出單一程序的耗電。顯存則列出 PyTorch 程序內的 allocated／reserved 峰值。

| 實測區間 | 牆鐘秒 | GPU 顯存 MiB（allocated／reserved） | 板卡能源 Wh | 採樣峰值 W |
|---|---:|---:|---:|---:|
| WebEye 三種子完整訓練 | 7.380 | 78.81／100 | 0.11406 | 80.48 |
| WebEye 三種子驗證前向 | 2.576 | 38.32／60 | 0.01297 | 24.24 |
| GPT‑2 正式確定性 BF16 萃取，含啟動與 I/O | 14.802 | 631.07／740 | 0.14556 | 98.58 |
| GPT‑2 初次 BF16 比對 | 14.528 | 631.07／740 | 0.13588 | 114.56 |
| GPT‑2 FP32 參考萃取 | 16.203 | 664.78／896 | 0.17450 | 105.27 |
| WebEye 首次全 CUDA 解碼，seed 17 | 8.269 | 144.00／220 | 0.09732 | 78.55 |
| WebEye 全 CUDA 解碼複核，seed 17 | 7.577 | 144.00／220 | 0.08930 | 76.86 |

前三段正式 GPU 工作彼此沒有重疊，合計 **24.758 秒、約 0.273 Wh 板卡能源**。CPU 資料整理、估計、bootstrap、測試與文件時間另計。最近詞中心與 HMM 的 CPU 解碼共 1.063 秒，訓練資料上的停留時間先驗擬合用 1.751 秒。完整 UTC 區間、逐種子資源與量測覆蓋率可供核對。[計算資源收據](output/overnight-20261203/compute-resources.json)與[原始板卡採樣](output/overnight-20261203/board-power.csv)

最後兩列另計，均包含重新載入後的共用 encoder 和五種 GPU 解碼。每輪各有 8 個板卡採樣點。共享與 Zipf 模型沿用相同 checkpoint 及僅在 train 擬合的先驗。[補充板卡採樣](output/overnight-20261203/decoder-board-power.csv)

WebEye 與 GPT‑2 均實作 OOM 縮批。WebEye 的受控測試在第二個 microbatch 注入 OOM，縮批並從整個有效批次重播，所得 checkpoint 與直接使用小批次相同。文字萃取另驗證視窗拆批、單視窗內縮小 logits 批次及斷點續跑。兩階段的正式 GPU 工作均以原定批次跑完。[WebEye 測試記錄](output/overnight-20261203/webeye/tests.log)

Ridge 的 CPU 執行（含折外預測、統計與存檔）用了 46.28 秒。兩個語料、兩種計算精度、每種 25 格，共保存 **100 個折 checkpoint**。每格含四組模型的係數、截距、訓練集標準化值與折分身份。重載驗證用了 36.34 秒，100 格全部復用，兩份折外預測、分母表與指標表的 SHA‑256 均與原次相同。[斷點重載收據](output/overnight-20261203/text/ridge_checkpoint_replay.json)與[正式 CPU 收據](output/overnight-20261203/text/checkpointed_evaluation/text_ablation_summary.json)

公開版提供訓練與重載收據、輸入指紋和統計表。實際重播 WebEye 或文字模型時，須在執行主機另行提供授權語料、對應的權重與特徵。版本可核對[夜間成果清單](output/overnight-20261203/artifact-manifest.json)及[文字實驗環境與命令](docs/research/text_model_ablation_5090.md)。
