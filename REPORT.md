# LexiGaze 實驗成果與分析總覽

**截至 2026-12-03 下午，研究進度為 L0 測量效度。** WebEye 因果 Transformer 在 29,282 筆有效驗證列判對 8,513 筆（29.07%）。14,481 筆跨行錯誤中有 67.92% 落在正上一行，分層後行中跨行率最高。逐區段時間視窗已能在揭題前固定可用輸入。四段十題的合成重播中，加入合格合成眼動時 9 題使用 Q，移除眼動時 10 題均回到 P。工程證據與實際讀者研究的缺口收錄於[開發進度、困難與最新產出](AFTERNOON_SUMMARY.md)及[碩論第四節草稿](docs/thesis_draft_l0_measurement_ceiling.md)。

夜間模型比較中，Zipf 停留先驗判對 8,237／29,282 筆（28.13%）。OneStop 與 GECO L2 同時留出讀者和文本後，額外加入驚奇度的讀者等權 Δρ 分別為 +0.00638、+0.00612。[本機 GPU 實驗報告](OVERNIGHT_EXPERIMENT_REPORT_20261203.md)

**11 月 30 日的跨版本盤點。** LexiGaze 已有可操作的閱讀與作答工作區。歷次實驗分別量到眼動位置誤差、閱讀行／詞定位表現，以及文字對閱讀時間的預測力。最接近產品問題的缺口，是同一次自然閱讀中，能否把品質合格的 webcam 訊號連到獨立的客觀作答，再驗證提供協助是否改善理解或延遲保留。目前研究層級仍為 **L0（測量效度）**。[研究方向與各層判準][方向]、[已整合的閱讀流程][閱讀流程]

## 從哪裡找證據

| 想回答的問題 | 從這裡讀 |
|---|---|
| 12 月 3 日下午有哪些新結果可引用？ | [跨行方向、水平座標與回掃比較](docs/research/webeye_line_crossing_analysis_20261203.md)、[逐區段時間視窗與十題重播](docs/research/time_horizon_leakage_verification.txt)、[本輪文件與 SHA-256](output/afternoon-20261203/artifact-manifest.json)。 |
| 同日的模型與題庫結果在哪裡？ | [WebEye 正式比較與 CUDA 複核](docs/research/webeye_gpu_evaluation_20261203.md)、[OneStop／GECO L2 雙重留出消融](docs/research/text_model_ablation_5090.md)、[兩題修訂與人審狀態](docs/research/overnight-item-review-20261203.json)、[夜間檔案清單](output/overnight-20261203/artifact-manifest.json)。 |
| 「99%」是什麼？webcam 能判到哪個詞？ | 分別見 [OZ 閱讀行定位](#oz-閱讀行定位)與 [WebEye 英文逐詞定位](#webeye-英文逐詞定位)。兩者的感測來源、標註單位與分母不同。 |
| 這個實驗版本收錄哪些文件？ | 根目錄的本報告、[彙總數據與來源雜湊][快照]、[主線閱讀功能][閱讀流程]及 [11 月作品說明][作品]。舊研究分支的來源連結固定到 commit。 |
| 歷史彙總及原始依據在哪？ | 直接讀取隨專案提供的[彙總快照][快照]與[歷史來源目錄](docs/research/historical-source-locations.md)。來源表區分隨倉庫取得的材料與僅在原研究環境保存的原件。 |

12 月夜間實驗從 `de48e1e` 建立，原研究版本記為 `70a4102`，公開版附有可逐位元核對的[原版驗證器](output/overnight-20261203/verify_prediction_schema_v1.py)。下午分析以該封存版本的權重、評分器和資料為基礎，來源與成品可依[跨行重播收據](output/afternoon-20261203/webeye/line_crossing_replay.json)及[逐區段驗證收據](output/afternoon-20261203/time-horizon/time-horizon-receipt.json)核對。

11 月盤點對照當時 GitHub `main` 的 `e3e8486`（11 月 26 日）與研究工作區 `codex/reading-learner-profile-flow` 的 `93d845d` 加上磁碟上的後續產物。WebEye 的原始檔案與十月分析留在研究工作區。快照保留關鍵彙總、來源路徑及 SHA-256。OZ 正式驗證另註明使用者貼回的終端輸出，以區別可由本機逐筆重算的結果。[數據與版本來源][快照]

## OZ 閱讀行定位

OZ 的問題是「一筆已整理的注視事件落在哪一行」。資料準備涵蓋 32 人、1,116 個試次、100,656 筆注視。可用 1,086 個試次、98,268 筆，另有 30 個試次、2,388 筆因版面與標註問題整組隔離。依讀者分為 20／6／6 人的訓練、驗證與測試集，35 個文字項目跨組重複。結果的泛化範圍限於這些材料上的未見讀者。[資料準備][OZ資料]、[切分與排除理由][OZ切分]

| 階段 | 比較與結果 | 如何解讀 |
|---|---|---|
| 9 月本機先導 | 同一讀者已曝光的 3 個試次，共 406 筆。最近行中心判對 389 筆，離線 Viterbi 判對 402 筆。 | 兩個試次有改善，一個退步。可用來檢查解碼與評分。 [逐試次分析][OZ先導] |
| 10 月合成 GPU 驗證，job `375298` | H100 上的小模型做 4 次參數更新，63 份輸出通過檔案檢查。 | 確認 GPU 訓練、儲存與載入途徑。 [工程收據][GPU收據] |
| 10 月 7 日正式驗證，job `375358` | 真實 OZ 訓練 679 個試次。6 位驗證讀者有 210 個試次，204 個可評分。20,281 筆中納入 19,815 筆，另 466 筆不合資格。 | 三種方法在相同分母評分，皆無運算失敗。此輪只報 validation。 [正式執行彙總][快照]、[當初的封裝規格][OZ封裝] |

| 正式驗證方法 | 判對／可評分 | 判錯 | 全部注視加總 | 六位讀者等權平均 |
|---|---:|---:|---:|---:|
| 最近行中心 | 19,589／19,815 | 226 | 98.859% | 98.794% |
| HMM | 19,572／19,815 | 243 | 98.774% | 98.735% |
| Transformer | 19,676／19,815 | 139 | **99.299%** | **99.239%** |

Transformer 在第 22 個 epoch 取得最佳 checkpoint，共跑 27 個 epoch。相較最近行中心，淨少錯 87 筆，按未四捨五入的分母計算提升 **0.439 個百分點**。同一行內即使看錯詞也會算對。11 月 23 日的 Nano5 清理紀錄確認該 run 的遠端目錄已移除。目前仍可核對終端彙總與本機切分、封裝收據。因缺少正式 run 的逐筆預測與 checkpoint，各類錯誤改對多少、是否集中在某位讀者，仍無法重算。[正式執行彙總與來源類型][快照]

## WebEye 英文逐詞定位

| 評估版本 | 分母與結果 | 可支持的判讀 |
|---|---|---|
| 原始 webcam／EyeLink 軌跡與 EOTT 對照 | WebEye 預選 3 人 × 2 試次，6/6 完成配對診斷、12 張圖完成目視核對，0/6 有足夠證據作正式區塊評分。單例 WebEye 提出 503 筆、EOTT 提出 575 幀的區塊評分請求，兩者合格數皆為 0。 | 可以查時序、座標轉換與失敗分母。WebEye 缺受測版本的確定詞框，EOTT 有畫面與 Tobii 參考、缺同段 webcam gaze 預測，正式詞／空白準確率留空。 [雙軌配對][配對]、[版面版本稽核][版本稽核]、[EOTT 比對][EOTT] |
| 作者英文處理表，未校正基準 v2 | 全表 310,931 列、22 人、2,103 試次。固定讀者切分 16／3／3。多行 validation 判對 **6,119／29,282（20.90%）**，3 位讀者等權為 **19.70%**。單行判對 3,855／10,008（38.52%），讀者等權 37.27%。 | 同時比對作者標註的詞位置與正規化字串。多行原請求 32,392 列，有效參考列中的缺預測仍計錯。作者 EyeLink 標註有誤差，test 保持封存。此版本也沒有獨立空白標註。 [英文基準][詞基準]、[評分契約][詞契約] |
| 校正模型工程包 | 多行 train 的有效參考有 151,255／151,480 筆可由公開候選表表示，validation 為 29,243／29,282。HMM、因果 Transformer 與可切換閱讀先驗完成 12 項測試及 64 筆 CPU 小型驗證，另完成獨立解包驗證。 | 可表示比例衡量候選表覆蓋。12 月 3 日已完成[本機正式模型對照](docs/research/webeye_gpu_evaluation_20261203.md)。WebEye 使用作者的 webcam 輸出，遷移到本系統的 UniGaze 管線仍需另驗。 [訓練包驗證][校正包] |
| **12 月 3 日，完整校正實驗** | 同一批 3 位多行驗證讀者、29,282 筆有效參考。因果 Transformer 判對 **8,513（29.07%，讀者等權 29.26%）**，Zipf 停留模型判對 8,237（28.13%）。 | 兩輪全 CUDA 解碼重現 Transformer 與兩種停留模型的逐筆輸出。HMM 有 157 筆在同一公開詞位置的相同詞框的標籤間因數值同分而異，CPU 7,261 筆正確，CUDA 7,309 筆。獨立空白標註仍缺。[WebEye 正式結果與分解](docs/research/webeye_gpu_evaluation_20261203.md) |
| **同日下午，跨行誤差重播** | 20,769 筆逐詞失敗中有 14,481 筆跨行（69.72%）。正上一行 9,836 筆、正下一行 2,830 筆、偏離兩行以上 1,815 筆。跨行時水平座標相對參考詞中心中位值偏右 63.17 px。 | 按位置的有效觀測數計算，行首、行中、行尾跨行率分別為 46.88%、51.53%、42.83%。只有 16 對相鄰取樣符合回掃代理，11 對的後一筆跨行。現有資料無法把主要誤差歸因於回掃。[分母、比較組與論文圖](docs/research/webeye_line_crossing_analysis_20261203.md) |

**詞頻與停留時間。** 10 月 12 日的多行 train 稽核涵蓋 16 人、943 試次。160,422 筆中有 151,480 筆有效詞標註，形成 17,511 段連續同標註觀測。24.48% 只有一個樣本，63.83% 的時間有上下界，固定每 32 筆重設狀態會切開 21.39% 的段落。可映射詞位置的 151,255 列中，150,593 列有可靠詞頻（99.56%）。這些段落的長度受取樣與截尾影響。[可行性分析][詞頻]、[原始彙總欄位][快照]

主要分析的 873 筆試次層級資料得到 Zipf 詞頻係數 −0.01493，逐次留出一人後落在 −0.04682 至 +0.01005，方向不穩定。證據支持進行小型機制比較的可行性。12 月 3 日已完成共享與詞頻調節停留時間的比較，三個 seed 的讀者等權差介於 −0.004 至 +0.051 個百分點。相同詞彙特徵自由進入模型的對照仍待驗。[12 月實跑](docs/research/webeye_gpu_evaluation_20261203.md)。[詞頻分析與敏感度][詞頻]、[10 月模型規格][詞模型]

## LexiGaze 自身的眼動、校正與融合

| 資料與問題 | 結果 | 證據邊界與來源 |
|---|---|---|
| 個人化姿勢校正 | 一次 13 目標 × 5 姿勢／距離條件的採集，留出姿勢區塊的平均像素誤差由 330.22 降至 228.91 px。 | 同次固定目標。跨次沿用的資料稽核中，85 個 session 只有 1 個標籤有合格重複、2 次獨立採集，且有 1 個來源衝突，判為 `not_ready`。重用比較只有合成案例。 [姿勢實測][姿勢]、[重用稽核][重用]、[合成檢查][重用模擬] |
| 游標能否替代真實注視？ | 7 檔的中位距離經時間平移從 223.6 降至 191.1 px。與錯配軌跡對照後，正確配對只在 1/7 排第一。用開始時校正預測結束時目標，中位誤差從 128.7 升至 137.9 px。 | 游標不宜作詞位置真值。既有自測未通過幾何來源完整性檢查（65 筆校正背景加起訖各 15 筆，共 95 筆）。另訂的 193 列實體量測缺完成收據。 [游標與負對照][游標]、[量測上限紀錄][上限] |
| 對未見讀者及跨資料集的泛化 | MPIIGaze 的 15 人、45,000 列，按人留出，EyePoseTinyCNN 平均角誤差 6.9450°，姿勢基準 9.1250°。轉到 Columbia 的 56 人、5,880 張圖，零視線基準 12.0455°，候選模型 14.2841°，未校正 UniGaze 17.6857°。 | Columbia 兩模型各有 **0/56** 人優於零基準。事後觀察提示水平座標方向可能不一致，正式結果仍為未通過。 [MPIIGaze][MPII]、[Columbia 凍結結果][Columbia] |
| GECO 注入漂移後的解碼 | 6/28 壓力測試涵蓋 37 個語言組別 × 讀者配對、97 個不同 trial ID。注入 +45 px 時，STOCK-T Surprisal 同行恢復 51.49%，二維空間基準 45.36%。0 px 時分別為 55.69% 與 66.58%。 | 改善隨漂移量而變，這張表計同行。較早的單 trial 逐詞結果與 10-trial 消融有各自的分母。 [壓力測試原表][壓力]、[早期逐詞消融][早期解碼]、[歷史設定與重現紀錄][歷史設定] |
| GECO 單試次融合與 RDS | 現存 demo CSV 有 7 個配置。原始空間基準 18.59%，Viterbi＋EM 96.79%，STOCK-T v3＋認知質量 93.59%。另一個逐詞實驗實有 **156 個唯一詞位置、11 種方法**。RRF 的 Spearman ρ 最高（0.6569），Sigmoid 的 Pearson r 最高（0.7503）。 | 逐詞 CSV 已重算 11 組相關。該程式以相同的總閱讀時間（TRT）加遮罩與雜訊產生模擬眼動，再與 TRT 比相關，無法獨立驗證閱讀困難或協助效果。舊報告所列 157 詞、6 法及 Linear 第一已由來源表校正。 [配置 CSV][解碼CSV]、[逐詞資料][逐詞]、[相關表][相關]、[產生方式][融合程式] |
| 品質加權融合 v2 | 合成 clean、drift、jitter、dropout、missing 各 6,144 列。總 MAE 由 0.092053 降至 0.089963，但 drift 由 0.113635 升至 0.118118。 | 預先固定的漂移條件失敗，維持離線比較用候選（shadow-only）。 [各條件結果與判定][融合v2] |

早期探索另涵蓋 5 份游標配對的解碼網格、L1/L2 的 POM 調參、25 個段落的多行 EM，以及 100 個合成試次的資料增強。多行 EM 和未校正 Viterbi 在該表皆為 100%。資料增強後 strict 由 2.51% 至 2.45%，group 由 10.84% 至 12.70%。CHI 四項探索中，各認知注入權重的 strict 結果同為 4.14%。Cross-attention 的 ρ 0.9791 來自 150 筆合成資料與人工建構的目標，另有停留特徵分解及模擬疲勞加權的結果。這些評分條件不能用來判定個人能力或疲勞。[游標配對][實測]、[網格][網格]、[POM 搜尋][POM]、[多行 EM][多行]、[資料增強][增強]、[CHI 探索][試算]、[合成目標的產生方式][CHI程式]

工程方面，批次表列出 70 次成功校正訓練。7/28 的七模組 GPU 檢查亦涵蓋 API 對無臉影像的預期拒絕。8 月另實測 CPU／CUDA、精度與延遲。在共用程序中，TF32 保留為明確選用。這些結果支持運算途徑可執行，實際閱讀精度仍依上表個別判讀。[批次表][校正批次]、[GPU 檢查][運算]、[推論效能與採用決定][硬體]

## 文字模型能預測多少閱讀時間？

| 實驗 | 主要結果與決定 |
|---|---|
| 6 月團隊 M3 的 XGBoost 評估 | 團隊報告記錄 GECO 留出 1,000 句、4,883 個內容詞，聚合閱讀時間的 ρ 為 0.437（TRT）與 0.386（gaze duration）。同一報告在 PROVO 記錄 0.619 與 0.611。下列 8 月 Ridge 比較使用不同模型與讀者等權統計。 [團隊設定、消融與統計表][五模組] |
| GECO → PROVO 零樣本遷移 | 凍結 v1.1 的 84 位讀者中，GECO lexical Ridge 的讀者平均 Spearman ρ 為 0.2205，僅字長已達 0.2951。Ridge 只在 7/84 人勝出。保留簡單詞彙基準。 [零樣本執行紀錄][遷移] |
| PROVO、GECO L2 的文字折分 | 加入 GPT-2 因果驚奇度後，TRT 的讀者等權 Δρ 分別為 +0.0121、+0.0121，文本等權為 +0.0301、+0.0191。熵特徵對 TRT 的額外增益接近零。後續合併兩語料擬合的文字元件有完整來源記錄，狀態為候選。 [語料內比較][語料]、[元件擬合][文字產物] |
| OneStop 獨立確認 | 180 人、30 篇文章、371,443 列 TRT。相對詞彙基準，讀者 Δρ +0.0063（95% CI +0.0054 至 +0.0073），文章 Δρ +0.0108（+0.0078 至 +0.0139），5/5 折為正。 |
| 骨幹替換與按讀者選模型 | Pythia-410M full 通過 PROVO 開發篩選，在 GECO L2 v2 未達預設取代門檻，保留 GPT-2。個人化比較使用 10 篇校正文本時，Δρ +0.000115，只有 5/19 人改善。 [PROVO 篩選][Pythia篩選]、[GECO 複驗][Pythia複驗]、[個人化可行性][個人模型] |

12 月的 A–D 消融另在每筆預測同時留出讀者與文本，並針對 GECO 的英語閱讀區塊安排折分。結果與區間見[讀者與文本雙重留出的文字消融](docs/research/text_model_ablation_5090.md)。

OneStop 的終點是閱讀時間。這支持英語文字元件有小幅且可重現的貢獻。讀者對特定詞的客觀作答、是否需要提示及提示後表現仍需各自測量。舊團隊報告另含 XGBoost、語言模型大小、混合效應分析與消融的歷史設定，引用時應保留各自的訓練與評估條件。[OneStop 固定確認結果][OneStop]、[團隊 M3 原報告][五模組]

## 讀者評估、選擇性眼動與可攜閱讀紀錄

| 日期與階段 | 已完成的結果 | 尚缺的證據 |
|---|---|---|
| 8/6–8/8 讀者評估與收案設計 | v2 在兩個合成條件各模擬 20,000 人，估計值與設定值的 Spearman ρ 分別為 0.8408、0.8448。v3 凍結測量設計。12 篇、96 個探測詞的演練題庫通過自動檢查。 | 操作性量尺、外部效標、獨立人審與正式招募仍待完成。收案敏感度模擬的樂觀／基準／悲觀情境為 128／144／208 人，均為條件試算。 [v2 模擬][評估v2]、[v3 契約][評估v3]、[題庫稽核][演練題庫]、[收案模擬][樣本規劃] |
| 8/17–8/19 現存資料盤點 | 1 人自測、1 個完成的 session、6 篇、48 筆複習偏好（39 不需／7 不確定／2 需要）、708 個詞框。649 筆眼動遙測均屬未驗證，正式閱讀眼動 **0 個 session**。系統走文字＋個人資料回退 F1。 | F2 選擇性融合只有規劃模擬與流程檢查，沒有可估計的人類增益。複習偏好也不能回填為答錯標籤。 [盤點][盤點]、[回退驗證][自動回退]、[規劃模擬][選擇模擬] |
| 8/23–8/25 客觀結果與題目設計 | D1 固定提示前語境字義作答，與信心、複習偏好、延遲回憶分開。D3 建立 6 個候選題族與獨立審查材料。E0 模擬顯示 3 人 × 6 題族最多 18 筆，無法支撐原確認設計。 | D3-R1 為 `STOP_NO_CONTACT`，E0 為 `STOP_E0_NOT_FEASIBLE_UNDER_CURRENT_CAP`。修訂的研究路徑只到設計決定。 [D1 決定][D1]、[D3 藍圖][D3]、[審查狀態][審題]、[E0 模擬][E0]、[後續路徑][後續路徑] |
| 9/7 → 10/26 閱讀產品流程 | 先閱讀、鎖定客觀答案、再填信心與複習偏好，最後自選回顧。9 月單次版 33 項軟體檢查及桌面瀏覽器操作通過。10 月版增加 JSON 匯出／重開，主線整合版為 **36/36 項測試通過**。 | 十題為示例。同次新語境作答與延遲保留是不同終點。10 月版的新檔案互動與手機流程仍待實機人工驗收。 [分版本驗收][閱讀流程]、[作品說明][作品] |

雙視角與選題資訊增益另有 CPU 工程原型及研究設計。本機分支的原契約可用 `git show 26f089d:docs/experiments/2026-08-05-multiview-information-gain-protocol.md` 查閱。後續研究方向將手機限定為有條件的比較，須先取得單 webcam 實體量測與明確失敗型態。後來的客觀作答方案也與早期以複習偏好作三分類標籤的 F0／F1／F2 分開。8 月證據帳本記錄 CHI Papers 與外部收案為 NO-GO，後續設計與軟體檢查均未提供新的人工核定。[CHI 證據帳本][帳本]、[資料分析與開發決策][資料決策]、[雙視角與客觀結果設計][雙視角]

**10/26–10/27 的論文分析。** 對十道示例題的 AI 桌面稽核指出一題可能有多種合理解釋、另一題可能無語境也能猜中。十題目前均作為示例，獨立審題材料已備妥，尚待人員審查。預測契約草案提出文字 T、加事前讀者證據 P、再加合格眼動 Q。現有紀錄的整次首題前時間界線，無法容納稍後段落的當次眼動。合成切分示範保留讀者 × 內容的獨立留出，並顯示內容群被橋接時須停止估計。若 Q 在未准入列逐筆回到同一 P，等權配對列的整體 Brier 改善等於「合格比例 × 合格列平均改善」。這些是方法推導、合成示例與冷啟動基準提案，尚無真實 T／P／Q 比較。[逐題稽核][題目稽核]、[人審材料][人審表]、[預測契約][預測]、[切分測試][切分]、[覆蓋率推導][覆蓋]、[冷啟動比較][冷啟動]

12 月 3 日完成兩道理解題的候選修訂。獨立人審仍為 0 人，兩題保留示例身分。[修訂狀態與審查條件](docs/research/overnight-item-review-20261203.json)

同日下午，預測驗證器新增逐區段規格 v2，並保留整場首題前規格 v1。v2 在每段第一題揭示前凍結該段全部目標的輸入。未來文字及眼動即使被標成較早取得，仍會遮蔽。四段十題的合成重播中，舊規格按解鎖時序供應文字時，有 3 題可使用眼動、7 題缺少合格文字基準。新規格在有合成眼動時有 9 題可使用眼動、1 題回退，移除眼動時 10 題均沿用同一題的 P。證據涵蓋時間、資料准入與回退，真實讀者的預測效能仍待評估。[逐區段驗證與重現指令](docs/research/time_horizon_leakage_verification.txt)與[逐題結果](output/afternoon-20261203/time-horizon/time-horizon-receipt.json)

## 研究判讀與未決問題

- **位置量測。** OZ 行別對照已顯示幾何基準很強。WebEye 逐詞基準則顯示多行定位仍有相當大誤差。若要判斷原系統是否改善，缺的是同一閱讀事件、相容幾何與獨立參考下的 UniGaze 比較。[OZ 彙總][快照]、[WebEye 基準][詞基準]、[個人校正文獻與現況][個人校正]
- **讀者與協助。** 目前可交付帶來源與時間的描述性閱讀紀錄。驗證下一層所缺的是經人審的客觀題、可用的事前證據，以及對未見讀者／題目的評估。提示是否有益還需要獨立的隨機化比較與延遲結果。回訪個人校正、用文字與事前個人資料預測作答、選擇提示時機，是原五模組系統上的候選研究問題。已在 WebEye 驗證集比較詞頻調節與共享停留時間，對其他讀者或感測系統的作用仍待驗證。[研究方向][方向]、[相鄰工作與新穎性分析][定位]、[方法與投稿調查][方法文獻]
- **11 月盤點範圍。** 11 月 26 日的主線變更是作品說明。11 月 30 日整合既有結果、重算 GECO 相關並核對分母。沒有新增受試者、模型訓練或效果估計。該次盤點沒有使用 GPU。先前版本的公式、圖表解說與示例可由固定版本回查。[作品說明][作品]、[舊版報告][舊報告]

[方向]: docs/research/historical-source-locations.md#source-d6b4d830c1
[快照]: docs/research/evidence-2026-11-30.json
[閱讀流程]: docs/CHI/2026-09-07-reading-learner-profile-core-v1.md
[作品]: docs/research/historical-source-locations.md#source-f178d3b2fc
[OZ資料]: docs/research/historical-source-locations.md#source-65cad5719d
[OZ先導]: docs/research/historical-source-locations.md#source-0f6e002f41
[OZ切分]: docs/research/historical-source-locations.md#source-6638067ac5
[OZ封裝]: docs/research/historical-source-locations.md#source-273d2e51c7
[GPU收據]: docs/research/historical-source-locations.md#source-494abdc30c
[配對]: docs/research/historical-source-locations.md#source-9a1c81cecb
[版本稽核]: docs/research/historical-source-locations.md#source-252a682f58
[EOTT]: docs/research/historical-source-locations.md#source-d9a3cc81f0
[詞基準]: docs/research/historical-source-locations.md#source-2255db1df8
[詞契約]: docs/research/historical-source-locations.md#source-340cd4cc97
[校正包]: docs/research/historical-source-locations.md#source-1e14009f20
[詞頻]: docs/research/historical-source-locations.md#source-83d27a4333
[詞模型]: docs/research/historical-source-locations.md#source-c0f4dccf7b
[早期解碼]: docs/research/historical-source-locations.md#source-beabfa670d
[歷史設定]: archive/docs/logs
[壓力]: docs/research/historical-source-locations.md#source-1d6cf39fba
[解碼CSV]: docs/research/historical-source-locations.md#source-4a13f5b8a1
[逐詞]: docs/research/historical-source-locations.md#source-867d83ceba
[相關]: docs/research/historical-source-locations.md#source-b7dd9e6bcd
[融合程式]: docs/research/historical-source-locations.md#source-8244cd44c7
[五模組]: docs/research/historical-source-locations.md#source-2b54d4011b
[網格]: docs/research/historical-source-locations.md#source-5424ceab36
[POM]: docs/research/historical-source-locations.md#source-9a41026be7
[多行]: docs/research/historical-source-locations.md#source-bd5a5471f5
[增強]: docs/research/historical-source-locations.md#source-5ac9abaeda
[試算]: docs/research/historical-source-locations.md#source-12ed84ba2b
[實測]: docs/research/historical-source-locations.md#source-0d0af7a18c
[校正批次]: docs/research/historical-source-locations.md#source-0cb9eb580b
[運算]: docs/research/historical-source-locations.md#source-d810753823
[硬體]: https://github.com/momonong/lexigaze/blob/73a0f04ee9f9d63722c18fcf608af97c6aa458b2/docs/experiments/2026-08-04-gaze-hardware-baseline.md
[游標]: docs/research/historical-source-locations.md#source-dc894d438a
[姿勢]: https://github.com/momonong/lexigaze/blob/47f0fe8924613092c35c4b1f8434e811ad3d8908/docs/experiments/2026-08-05-gaze-motion-run-001.md
[MPII]: https://github.com/momonong/lexigaze/blob/e083f74cda43244d259294e7e811f5fc4879f073/docs/experiments/2026-08-08-subject-heldout-gaze-diversity-v1-run-001.md
[Columbia]: https://github.com/momonong/lexigaze/blob/d54b731ff07459cc5673e1e5b17a0447e236dc7c/docs/experiments/2026-08-08-columbia-cross-domain-gaze-v2-run-001.md
[上限]: docs/research/historical-source-locations.md#source-3825b66091
[重用]: docs/research/historical-source-locations.md#source-38e685c193
[重用模擬]: docs/research/historical-source-locations.md#source-dd02d4e50f
[遷移]: https://github.com/momonong/lexigaze/blob/bd8916afe3c9812e6fb0c6ec278c26ff2876a917/docs/PROVO_ZERO_SHOT_EXECUTION_LOG_2026-08-03.md
[語料]: https://github.com/momonong/lexigaze/blob/3205d50e55d38cb70f1481cfe3788655761c5733/docs/experiments/2026-08-05-text-model-generalization-run-001.md
[OneStop]: https://github.com/momonong/lexigaze/blob/d25d38120c2fd31f734cc372ad25d74b9c344d69/docs/experiments/2026-08-05-onestop-confirmation-run-001.md
[文字產物]: https://github.com/momonong/lexigaze/blob/153a521684b33fa236652386f3e3bf3fdd675392/docs/experiments/2026-08-06-production-text-artifact-run-001.md
[Pythia篩選]: https://github.com/momonong/lexigaze/blob/c90094bfacf2f64937c4b67db1b37cef23b7f7a2/docs/experiments/2026-08-08-non-cn-text-backbone-provo-dev-run-001.md
[Pythia複驗]: https://github.com/momonong/lexigaze/blob/c90094bfacf2f64937c4b67db1b37cef23b7f7a2/docs/experiments/2026-08-08-pythia-geco-l2-replication-v2-run-001.md
[個人模型]: https://github.com/momonong/lexigaze/blob/5b3dda0b0622a93f936fb7acaa6fc661e90a9670/docs/experiments/2026-08-08-personalized-backbone-matching-feasibility-v1-run-001.md
[融合v2]: https://github.com/momonong/lexigaze/blob/582fe0a342b07be2e77e8da08366eec79eef78e0/docs/experiments/2026-08-07-quality-aware-text-fusion-v2-run-001.md
[評估v2]: https://github.com/momonong/lexigaze/blob/35bfeb7967b9d5b860fb8ec8a81883e0dc608596/docs/reader_assessment/PROGRESS_LOG.md
[評估v3]: https://github.com/momonong/lexigaze/blob/4498cb72b9fc43b8a9a02aeebfa5b21236f6570e/docs/reader_assessment/MEASUREMENT_DESIGN_V3.md
[演練題庫]: https://github.com/momonong/lexigaze/blob/dab8df320c133ba5f423d00f7fbebbd2548312a7/docs/experiments/2026-08-08-general-collection-bank-v1-audit.md
[樣本規劃]: https://github.com/momonong/lexigaze/blob/dab8df320c133ba5f423d00f7fbebbd2548312a7/docs/experiments/2026-08-08-general-collection-sample-size-v1-run-001.md
[選擇模擬]: https://github.com/momonong/lexigaze/blob/a0c337f3bf8005a82162efe198968d70a7d7373e/docs/CHI/experiments/2026-08-17-reliability-aware-selective-fusion-power-v1.md
[盤點]: docs/research/historical-source-locations.md#source-6006ea5b5b
[自動回退]: https://github.com/momonong/lexigaze/blob/a0c337f3bf8005a82162efe198968d70a7d7373e/docs/CHI/experiments/2026-08-17-current-data-fusion-smoke-v1.md
[D1]: docs/research/historical-source-locations.md#source-5681d97a4d
[D3]: docs/research/historical-source-locations.md#source-44ea15f0dc
[審題]: docs/research/historical-source-locations.md#source-06d88907aa
[E0]: docs/research/historical-source-locations.md#source-190d68652b
[後續路徑]: docs/research/historical-source-locations.md#source-ca40b8a89f
[方法文獻]: docs/research/historical-source-locations.md#source-cbda6a38e9
[個人校正]: docs/research/historical-source-locations.md#source-454e4e57d8
[定位]: docs/research/historical-source-locations.md#source-d8fd7af6c5
[題目稽核]: docs/research/historical-source-locations.md#source-93e96402c6
[人審表]: docs/research/historical-source-locations.md#source-bb98ec6ee7
[切分]: docs/research/historical-source-locations.md#source-8b3927ad81
[預測]: docs/research/historical-source-locations.md#source-71c79c7fa3
[覆蓋]: docs/research/historical-source-locations.md#source-b26aca5775
[冷啟動]: docs/research/historical-source-locations.md#source-420bc63a79
[CHI程式]: docs/research/historical-source-locations.md#source-5c3cf78654
[帳本]: https://github.com/momonong/lexigaze/blob/a0c337f3bf8005a82162efe198968d70a7d7373e/docs/CHI/2026-08-17-reliability-aware-selective-fusion-evidence-ledger.md
[資料決策]: docs/research/historical-source-locations.md#source-3be1f80f02
[雙視角]: docs/research/historical-source-locations.md#source-db31d26d35
[舊報告]: https://github.com/momonong/lexigaze/blob/e3e84861908af61a6772b119dd6757a34d8b16b6/REPORT.md
