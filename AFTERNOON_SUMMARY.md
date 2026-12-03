# LexiGaze 開發進度與實驗交接

**2026 年 12 月 3 日下午，臺北時間。** LexiGaze 已有可鎖答、填信心、選擇複習及匯出／重開紀錄的閱讀原型。研究已能量化眼動定位誤差，也能檢查每段揭題前可使用哪些資料。目前停在 **L0 測量效度**。離「用眼動決定何時幫助讀者」還缺經獨立審查的題目，以及同一次閱讀中可配對的合格眼動和客觀作答。[歷次實驗總覽](REPORT.md) · [閱讀產品與驗收範圍](docs/CHI/2026-09-07-reading-learner-profile-core-v1.md)

## 本輪完成的工作

- **重現並拆解全部 14,481 筆 WebEye 跨行錯誤。** 從既有第 3 個 epoch、seed 17 的權重在本機重算，29,282 筆有效參考中判對 8,513 筆（29.07%）。20,769 筆逐詞失敗中有 69.72% 跨行。跨行子集有 9,836 筆錯到正上一行（67.92%）、2,830 筆錯到正下一行（19.54%）、1,815 筆偏離至少兩行（12.53%）。圖表與數據保留各自的分母。[分析與重現命令](docs/research/webeye_line_crossing_analysis_20261203.md) · [320 DPI 論文圖](figures/webeye_line_crossing_error_dist.png) · [完整彙總](output/afternoon-20261203/webeye/line_crossing_summary.json)
- **檢查跨行是否集中在換行回掃。** 跨行取樣的 webcam 水平座標相對參考詞中心，中位偏右 63.17 px，四分位範圍 −187.72 至 +246.70 px。按各位置的有效參考數計算，行首、行中、行尾跨行率分別為 46.88%、51.53%、42.83%。嚴格符合回掃代理的 16 對相鄰取樣中有 11 對跨行（68.75%），同樣移到下一參考行、但未符合代理的對照為 548／716（76.54%）。目前能辨認誤差偏向上方，仍無法從這些樣本判定回掃是主因。[位置分層與回掃比較](docs/research/webeye_line_crossing_analysis_20261203.md)
- **把輸入截止點推進到每一區段。** 同段所有題目的輸入，在該段完成閱讀、第一題揭示前固定。當段與先前區段的合格文字、眼動得以依來源納入，未來資料即使倒填時間仍會遮蔽。沒有合格眼動時沿用同題的 P（文字加獨立的事前讀者資料），缺乏獨立支持時沿用 T（文字）。驗證器同時支援原先整場首題前的規格。[驗證器](scripts/verify_prediction_schema.py) · [驗證結果與命令](docs/research/time_horizon_leakage_verification.txt)
- **完成可供作者審閱的碩論第四節。** 四個小節依序處理 OZ 的行級定位、WebEye 的逐詞與跨行誤差、OneStop／GECO L2 的閱讀時間，以及作答前的證據視窗。每組數字都附資料來源、評分單位與適用範圍。[繁體中文章節草稿](docs/thesis_draft_l0_measurement_ceiling.md)

## 系統與研究分別走到哪裡

| 問題 | 已取得的結果 | 目前的判讀界線 |
|---|---|---|
| 能把一次注視放回原文哪一行嗎？ | OZ 對 6 位留出讀者判對 19,676／19,815 筆（99.30%）。最近行中心法已達 98.86%，Transformer 多判對 87 筆。 | 行內錯詞仍算判對。正式作業的遠端逐筆檔與權重已清理，僅存終端彙總及切分收據。[歷史證據快照](docs/research/evidence-2026-11-30.json) |
| 一般 webcam 能指出讀者正在看的詞嗎？ | WebEye 的 3 位驗證讀者中，原始詞標註為 20.90%，最近詞中心為 25.72%，因果 Transformer 為 29.07%。加入 Zipf 停留時間先驗後降至 28.13%，少判對 276 筆。 | 數字描述與作者參考標註的一致性。公開詞框的版本、獨立空白標註、其他讀者及 LexiGaze 自有攝影機仍限制外推。[模型比較與評分定義](docs/research/webeye_gpu_evaluation_20261203.md) |
| 文字模型能預測什麼？ | 同時留出讀者和文本後，GPT‑2 驚奇度讓讀者等權 Spearman ρ 在 OneStop 增加 0.00638，在 GECO L2 增加 0.00612。兩個 95% 區間均高於零。 | 預測目標是正值逐詞總閱讀時間。GECO 為一部小說，額外加入預測熵的區間涵蓋零。理解正確率需另行實測。[完整估計與區間](docs/research/text_model_ablation_5090.md) |
| 四段閱讀、十道題能否在作答前取得合法輸入？ | 按合成解鎖順序提供文字時，舊規格 3 題能使用眼動、7 題基準輸入遭拒。逐段規格在提供合成眼動時 9 題使用眼動、1 題回退至 P。移除眼動後，10 題均回到 P。 | 原生閱讀程式實際執行，時鐘、獨立支持、眼動與作答均為合成。這組結果驗證輸入與回退邏輯。實際作答預測仍待評估。[逐題結果與否定案例](output/afternoon-20261203/time-horizon/time-horizon-receipt.json) |
| 讀者目前實際能使用哪些功能？ | 閱讀、鎖定客觀作答、回報信心、標示複習偏好，以及本機匯出與重開紀錄。整合版已有 36／36 項軟體測試的歷史紀錄。 | 最新檔案操作與手機流程尚待人工實機驗收。十道題仍屬示例，兩道理解題已有修訂稿，完成的獨立審查為 0。[閱讀流程](docs/CHI/2026-09-07-reading-learner-profile-core-v1.md) · [題庫審查狀態](docs/research/overnight-item-review-20261203.json) |

## 卡在哪裡

1. **定位誤差大於詞的尺度。** 同一模型常把樣本放到上方相鄰行。位置分析已找出偏移量與高錯誤區，但參考本身有誤差，且只有三位驗證讀者。要區分校正漂移、版面對位與真實回掃，需要可信的逐試次詞框和獨立事件標註。[跨行分析](docs/research/webeye_line_crossing_analysis_20261203.md)
2. **准入規則已可執行，實際閱讀證據仍缺。** 逐段驗證器需要可信的事件順序、同意授權、版面綁定及通過獨立感測誤差檢查的眼動。既有可攜紀錄可重播閱讀順序，缺少這些來源證明。下一個可判定的研究問題，是眼動能否在同一批留出讀者與題目上，提升相對於文字加事前讀者資料的作答預測。[時間視窗驗證](docs/research/time_horizon_leakage_verification.txt)
3. **客觀題與學習結果尚未接上。** 兩道修題目前分別處理「可能有另一個合理答案」與「不看文章也能猜到答案」的問題。需要有語境及無語境的獨立盲審，再以真實作答確認讀者使用何種線索。若要回答提示有沒有幫助，還需介入比較與延遲保留結果。[審題材料與判準](docs/research/overnight-item-review-20261203.json)

## 版本與重現

- **agy 與版本。** 在專案根目錄開啟 [GEMINI.md](GEMINI.md) 或 [README.md](README.md)，即可進入本頁及[實驗成果與分析總覽](REPORT.md)。夜間實驗從 `de48e1e` 建立，原研究紀錄以 `70a4102` 標識當時的評分版本。公開版附有[原版驗證器](output/overnight-20261203/verify_prediction_schema_v1.py)與可攜的彙總收據。可從[下午檔案與 SHA-256 清單](output/afternoon-20261203/artifact-manifest.json)及[夜間版本清單](output/overnight-20261203/artifact-manifest.json)核對文件與數據。
- **WebEye。** 使用本機 RTX 5090 Laptop 的 `cuda:0` 重播 validation，八組主要彙總均與兩份既有評分收據一致。另從原始座標與公開詞框獨立核算行差、位置機會數、水平偏移及三組相鄰取樣比較。15 項 WebEye 測試通過，包含人為注入一次 CUDA 記憶體不足後的縮批重播。論文圖為 3,776 × 1,712 像素，已目視核對數值標籤、圖例與腳注。[重播程式](scripts/analyze_webeye_line_crossing.py) · [程式與圖檔雜湊](output/afternoon-20261203/webeye/line_crossing_replay.json) · [統計回歸測試](scripts/test_analyze_webeye_line_crossing.py)
- **時間視窗。** 重播固定的原生閱讀程式，20／20 項舊規格的命令列結果與封存版一致。逐題比較揭題前及事後重播，10／10 題的三組輸入與路由相同。刪除未來候選，或改寫其文字、眼動值與可用時間，結果仍相同。22 項時間驗證測試通過，獨立重播得到相同的收據、合成範例與時序摘要。[重播工具](scripts/replay_time_horizon_admission.py) · [測試](scripts/test_verify_prediction_schema.py) · [可重用合成範例](output/afternoon-20261203/time-horizon/sequential-synthetic-manifest.json)
- **論文編寫。** 章節採用本機 Scientific Writing 2.3 整理證據與引註。方法工具書目依安裝版記載為 Kassis 等人（2026），*Scientific Agent Skills*，arXiv:2609.00065。草稿保留作者審定，實驗數字取自上列專案收據。
