# 歷史報告與原始收據的位置

12 月的模型、統計與圖表可直接由[實驗成果與分析總覽](../../REPORT.md)及[本機 GPU 報告](../../OVERNIGHT_EXPERIMENT_REPORT_20261203.md)查閱。下列較早的原件分布在主專案、巢狀研究工作區和相鄰的論文專案。2026-12-03 在原研究機逐一核對下表路徑，並重驗 11 月快照的 19 個來源雜湊，全數相符。[11 月彙總與來源 SHA-256](evidence-2026-11-30.json)

表中「隨專案取得」連結可在一般 checkout 直接開啟。僅在原研究環境保存的材料列出來源相對位置、版本與雜湊，並連至隨專案提供的結果摘要。具備原件時可另比對前 12 位 SHA-256。

## 主專案

本組的根目錄為 LexiGaze 專案的 `.`。

| 來源 | 此根目錄下的路徑 | 隨專案取得 | 可核對的 Git 版本 | SHA-256 前 12 位 |
|---|---|---|---|---|
| <a id="source-dd6b466d0f" name="source-dd6b466d0f"></a>已整合的閱讀流程 | `docs/CHI/2026-09-07-reading-learner-profile-core-v1.md` | [原件](../../docs/CHI/2026-09-07-reading-learner-profile-core-v1.md) | 工作區檔案 | `6d196b9924d4` |
| <a id="source-f178d3b2fc" name="source-f178d3b2fc"></a>11 月作品說明 | `docs/portfolio.md` | [原件](../../docs/portfolio.md) | 工作區檔案 | `f0b8bff2d011` |
| <a id="source-beabfa670d" name="source-beabfa670d"></a>早期逐詞消融 | `docs/NeurIPS/RESULT.md` | [原件](../../docs/NeurIPS/RESULT.md) | 工作區檔案 | `eff8ce6c4d9b` |
| <a id="source-1d6cf39fba" name="source-1d6cf39fba"></a>壓力測試原表 | `output/NeurIPS/experiments/2026-06-28_noise_stress_test_summary.txt` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `a4a28958146b` |
| <a id="source-4a13f5b8a1" name="source-4a13f5b8a1"></a>配置 CSV | `output/demo_system_comparison.csv` | [原件](../../output/demo_system_comparison.csv) | `e3e84861908a` | `4af034bae519` |
| <a id="source-867d83ceba" name="source-867d83ceba"></a>逐詞資料 | `output/fused_rds_dataset.csv` | [原件](../../output/fused_rds_dataset.csv) | `e3e84861908a` | `cf87c5f5594d` |
| <a id="source-b7dd9e6bcd" name="source-b7dd9e6bcd"></a>相關表 | `output/fusion_evaluation_summary.csv` | [原件](../../output/fusion_evaluation_summary.csv) | `e3e84861908a` | `9b32b2ebd197` |
| <a id="source-8244cd44c7" name="source-8244cd44c7"></a>融合程式 | `scripts/experiment_fusion.py` | [原件](../../scripts/experiment_fusion.py) | `e3e84861908a` | `9698337e7f79` |
| <a id="source-2b54d4011b" name="source-2b54d4011b"></a>團隊設定、消融與統計表 | `GROUP.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `05aab89e9356` |
| <a id="source-5424ceab36" name="source-5424ceab36"></a>網格 | `output/hyperparameter_optimization_report.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `b21df93af949` |
| <a id="source-9a41026be7" name="source-9a41026be7"></a>POM 搜尋 | `output/l1_l2_adaptive_pom_optimization.csv` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `2e89d73c6638` |
| <a id="source-bd5a5471f5" name="source-bd5a5471f5"></a>多行 EM | `output/multiline_em_anchoring_report.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `75f658374643` |
| <a id="source-5ac9abaeda" name="source-5ac9abaeda"></a>資料增強 | `output/data_augmentation_experiment_report.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `f5e70788fea9` |
| <a id="source-12ed84ba2b" name="source-12ed84ba2b"></a>CHI 探索 | `output/chi_experiments_report.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `1a78a7b62c84` |
| <a id="source-0d0af7a18c" name="source-0d0af7a18c"></a>游標配對 | `output/empirical_evaluation_report.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `23de40b513e5` |
| <a id="source-0cb9eb580b" name="source-0cb9eb580b"></a>校正批次 | `output/batch_calibration_training_summary.csv` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `f1b51133ee66` |
| <a id="source-d810753823" name="source-d810753823"></a>GPU 檢查 | `output/full_system_gpu_verification_report.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `c1ba86dceca6` |
| <a id="source-dc894d438a" name="source-dc894d438a"></a>游標與負對照 | `.tmp/cursor-gaze-existing-data-v1-report.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `759c807daef2` |
| <a id="source-5c3cf78654" name="source-5c3cf78654"></a>合成目標的產生方式 | `scripts/run_chi_experiments.py` | [彙總與來源雜湊](evidence-2026-11-30.json) | `e3e84861908a` | `2a264425433a` |

## 巢狀研究工作區

本組的根目錄為 LexiGaze 專案的 `.tmp/workspaces/webcam-gaze-measurement-ceiling-v1`。

| 來源 | 此根目錄下的路徑 | 隨專案取得 | 可核對的 Git 版本 | SHA-256 前 12 位 |
|---|---|---|---|---|
| <a id="source-d6b4d830c1" name="source-d6b4d830c1"></a>研究方向與各層判準 | `PROJECT_NORTH_STAR.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `93d845d4d7dc` | `c5a4badf2fd8` |
| <a id="source-65cad5719d" name="source-65cad5719d"></a>OZ資料 | `scripts/oz_preparation/READINESS.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `b5b73e44d33c` |
| <a id="source-0f6e002f41" name="source-0f6e002f41"></a>逐試次分析 | `data/oz_pilot_v1/run-001/RESULTS.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `0b15e7e08656` |
| <a id="source-6638067ac5" name="source-6638067ac5"></a>切分與排除理由 | `scripts/line_assignment/READINESS.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `0c063d287daa` |
| <a id="source-273d2e51c7" name="source-273d2e51c7"></a>當初的封裝規格 | `scripts/oz_round1/README.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `e6c494c01666` |
| <a id="source-494abdc30c" name="source-494abdc30c"></a>GPU收據 | `data/oz_round1_v1/smoke375298-receipt.json` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `bf265da8d10f` |
| <a id="source-9a1c81cecb" name="source-9a1c81cecb"></a>雙軌配對 | `docs/CHI/2026-10-08-webeye-paired-trace-stage-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `c9f58aabd7d4` |
| <a id="source-252a682f58" name="source-252a682f58"></a>版面版本稽核 | `docs/CHI/2026-10-09-webeye-word-time-evidence-audit-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `07a8e193f120` |
| <a id="source-d9a3cc81f0" name="source-d9a3cc81f0"></a>EOTT 比對 | `docs/CHI/2026-10-09-paired-reading-sample-readiness-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `8383175a47fb` |
| <a id="source-2255db1df8" name="source-2255db1df8"></a>英文基準 | `docs/CHI/2026-10-09-webeye-english-reference-benchmark-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `a89cb036ff3b` |
| <a id="source-340cd4cc97" name="source-340cd4cc97"></a>評分契約 | `docs/CHI/2026-10-09-webeye-english-reference-benchmark-amendment-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `d909726e0385` |
| <a id="source-1e14009f20" name="source-1e14009f20"></a>訓練包驗證 | `docs/CHI/2026-10-09-webeye-english-correction-training-package-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `0cc893e8ecf0` |
| <a id="source-83d27a4333" name="source-83d27a4333"></a>可行性分析 | `docs/CHI/2026-10-12-webeye-train-duration-frequency-feasibility-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `2d8fb7cf1ded` |
| <a id="source-c0f4dccf7b" name="source-c0f4dccf7b"></a>10 月模型規格 | `docs/CHI/2026-10-12-webeye-lexical-duration-model-experiment-spec-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `c4997a124f67` |
| <a id="source-3825b66091" name="source-3825b66091"></a>量測上限紀錄 | `docs/experiments/2026-08-10-webcam-gaze-measurement-ceiling-v1-log.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `93d845d4d7dc` | `9744009cdccb` |
| <a id="source-38e685c193" name="source-38e685c193"></a>重用稽核 | `docs/experiments/results/2026-09-07-calibration-reuse-readiness-v1.json` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `6a39b75f079b` |
| <a id="source-dd02d4e50f" name="source-dd02d4e50f"></a>重用模擬 | `docs/experiments/results/2026-09-07-calibration-reuse-synthetic-check-v1.json` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `8779b5038ed7` |
| <a id="source-6006ea5b5b" name="source-6006ea5b5b"></a>盤點 | `docs/CHI/experiments/2026-08-18-current-data-inventory-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `93d845d4d7dc` | `ca3a0474a2e6` |
| <a id="source-5681d97a4d" name="source-5681d97a4d"></a>D1 決定 | `docs/CHI/2026-08-23-d1-objective-outcome-and-closure-decision.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `93d845d4d7dc` | `9cfaee03dc40` |
| <a id="source-44ea15f0dc" name="source-44ea15f0dc"></a>D3 藍圖 | `docs/CHI/2026-08-23-d3-learner-profile-instrument-blueprint.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `93d845d4d7dc` | `97bab42c2609` |
| <a id="source-06d88907aa" name="source-06d88907aa"></a>審查狀態 | `docs/CHI/2026-08-24-d3-r1-pre-contact-governance-and-release-readiness-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `d8066ad8ec10` |
| <a id="source-190d68652b" name="source-190d68652b"></a>E0 模擬 | `docs/CHI/experiments/2026-08-25-e0-feasibility-simulation-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `bae4392ce8ee` |
| <a id="source-ca40b8a89f" name="source-ca40b8a89f"></a>後續路徑 | `docs/CHI/2026-08-25-chi-decisive-evidence-plan-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `4ae7c0c5999b` |
| <a id="source-cbda6a38e9" name="source-cbda6a38e9"></a>方法與投稿調查 | `docs/CHI/2026-09-07-method-and-publication-survey.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `fbf45997a444` |
| <a id="source-454e4e57d8" name="source-454e4e57d8"></a>個人校正文獻與現況 | `docs/CHI/2026-09-07-personal-calibration-research-survey.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `4896f753ebdf` |
| <a id="source-d8fd7af6c5" name="source-d8fd7af6c5"></a>相鄰工作與新穎性分析 | `docs/CHI/2026-08-25-chi-adjacent-work-and-novelty-map-v1.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | 工作區檔案 | `fc0625e48afc` |
| <a id="source-3be1f80f02" name="source-3be1f80f02"></a>資料分析與開發決策 | `docs/CHI/2026-08-18-data-analysis-goals-to-development-decisions.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `93d845d4d7dc` | `1b8f8b641c70` |
| <a id="source-db31d26d35" name="source-db31d26d35"></a>雙視角與客觀結果設計 | `docs/CHI/2026-08-21-objective-outcomes-external-score-and-dual-view-amendment.md` | [彙總與來源雜湊](evidence-2026-11-30.json) | `93d845d4d7dc` | `286be870f8e0` |

## 論文專案

本組的根目錄為 LexiGaze 專案的 `../thesis`。

| 來源 | 此根目錄下的路徑 | 隨專案取得 | 可核對的 Git 版本 | SHA-256 前 12 位 |
|---|---|---|---|---|
| <a id="source-93e96402c6" name="source-93e96402c6"></a>題目稽核 | `reports/overnight-20261026/lexigaze/item-audit.md` | [題庫審查摘要](overnight-item-review-20261203.json) | 工作區檔案 | `34909b6cd76f` |
| <a id="source-bb98ec6ee7" name="source-bb98ec6ee7"></a>人審材料 | `reports/overnight-20261026/lexigaze/item-review-materials.md` | [題庫審查摘要](overnight-item-review-20261203.json) | 工作區檔案 | `e5e5f8d5c820` |
| <a id="source-8b3927ad81" name="source-8b3927ad81"></a>切分測試 | `reports/overnight-20261026/lexigaze/synthetic-split-audit.md` | [題庫審查摘要](overnight-item-review-20261203.json) | 工作區檔案 | `fb7ad18f01ec` |
| <a id="source-71c79c7fa3" name="source-71c79c7fa3"></a>預測契約 | `reports/overnight-20261026/lexigaze/prediction-design.md` | [題庫審查摘要](overnight-item-review-20261203.json) | 工作區檔案 | `4608c520bac9` |
| <a id="source-b26aca5775" name="source-b26aca5775"></a>覆蓋率推導 | `reports/overnight-20261026/lexigaze/coverage-utility-decision.md` | [題庫審查摘要](overnight-item-review-20261203.json) | 工作區檔案 | `50dfae454bce` |
| <a id="source-420bc63a79" name="source-420bc63a79"></a>冷啟動比較 | `reports/overnight-20261026/lexigaze/cold-start-baseline-choice.md` | [題庫審查摘要](overnight-item-review-20261203.json) | 工作區檔案 | `c4e4134b0ded` |
