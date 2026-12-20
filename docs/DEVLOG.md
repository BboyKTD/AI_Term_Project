# 開發紀錄與交接文件（投資組合健檢助手）

> 這份文件給「接手的人」或「新的 Claude Code session」讀，讀完就能接續開發。
> 每完成一個階段請更新「目前進度」與「討論與決策紀錄」。最後更新：2026-12-19。

## 1. 專案目標

AI 課程期末專案（**繳交期限 2026-12-21**），依 `AI_Project_Plan.pdf` 實作：

- 使用者輸入自己的持股（純個股、純 ETF 或混合）。
- 把 ETF 拆成成分股（look-through），合併同一家公司的直接與間接曝險。
- 計算集中度、ETF 重疊度、情境試算，並以圖表呈現。
- 用生成式 AI 解釋結果、回答追問。**數字一律由程式計算，AI 只負責解釋。**

## 2. 討論與決策紀錄（依時間）

| # | 決策 | 理由 / 備註 |
|---|------|-------------|
| 1 | 範圍只做**台股與台灣上市櫃 ETF**，不碰國外市場 | 資料來源單純、可驗證 |
| 2 | LLM **三家都支援**（Claude / OpenAI / Gemini），使用者可選 | 助教用自己的 key 跑，以環境變數提供 |
| 3 | 以 **Colab** 繳交 | 過去作業都用 Colab |
| 4 | 不限定標的，使用者自行輸入部位 | |
| 5 | ETF 成分股取得流程：**使用者 CSV 覆蓋 → MoneyDJ 爬取 → 本地快照 → LLM 搜尋＋程式驗證** | LLM 搜尋結果必須附來源網址、能對應到台股代號、權重合計 ≤ 100.5% 才採用 |
| 6 | 介面用 **Gradio**（不用 Streamlit） | Colab 內可直接 `share=True` 開啟 |
| 7 | **HHI 只算已拆解部位**，並同時顯示涵蓋率 | 未拆解部分（期貨、現金等）不硬塞進集中度 |
| 8 | Claude 開啟**拒答時的伺服器端 fallback** | `server-side-fallback-2026-07-01` + `fallbacks="default"` |
| 9 | 模型可由使用者**從建議清單選或自行輸入** | Dropdown `allow_custom_value=True` |
| 10 | 環境只裝在專案 `.venv`，**不影響全域** | 使用者要求 |
| 11 | 回覆與提問一律用**繁體中文**；遇到值得討論的點要**先停下來討論** | 使用者要求 |
| 12 | 每次 commit 前需經使用者同意 | |
| 13 | Colab 透過**公開 GitHub repo** 取得程式碼（notebook 第一格 git clone） | 使用者選擇；為此已用 git filter-repo 把 `AI_Project_Plan.pdf` 從歷史移除並加入 .gitignore（PDF 仍在本機），commit hash 因此改變 |
| 14 | `gradio>=6.0`；pandas 2.x / 3.x 都支援 | `launch(css=, js=)` 是 Gradio 6 的寫法；Colab 可能預裝 pandas 2 |
| 15 | API key 在 Colab 用 **Secrets**（`userdata.get`）讀入環境變數 | 沒 key 也能跑計算與圖表 |
| 16 | Colab Secret 名稱接受別名（`OpenAI`、`Claude`、`Gemini` 等，見 notebook 的 `SECRET_ALIASES`）；第一格若專案已存在就 `git pull` | 2026-12-19 使用者實測：Secret 取名 `OpenAI` 讀不到 |
| 17 | **近期動態**：AI 分頁勾選「報告加入近期動態」後，用網路搜尋整理前 5 大公司、前 3 大產業近 30 天消息，附來源連結，另立段落標示「未經程式驗證」，不進數字核對 | 使用者希望有 key 時能用最新資料；呼應計畫書「LLM 搜尋最近資料」 |
| 18 | **成分股更新由使用者決定**：資料超過 14 天、沒日期或來自快照時，「資料狀態」分頁提示天數並提供按鈕；AI 搜尋結果需驗證通過、日期較新、台股涵蓋率不少於原資料 5 個百分點以上才替換，否則保留原資料 | 使用者提議：間隔不久就不必更新，讓使用者自己選；14 天是因 MoneyDJ 平常就落後 7～10 天 |
| 19 | **CSV 範本**（含 BOM，Excel 開啟不亂碼）；讀檔自動辨識 UTF-8／Big5；代號被 Excel 去掉開頭 0 時自動補回並提醒 | 使用者提問是否提供範例檔；檢查時發現 Windows Excel 存 CSV 預設 Big5、會把 0050 存成 50 |
| 20 | **健檢警示**（`health.py`）：單一公司 ≥10% 注意／≥20% 警示（參考國內股票型基金單一公司上限 10%）、產業 ≥30%／≥50%、有效持股數 <10／<5、ETF 重疊 ≥40%／≥70%、隱藏曝險、槓桿反向 ETF、未拆解 ≥10%；放第一個分頁並寫入 AI 摘要 | 使用者選擇四項擴充全做（12/19） |
| 21 | **與大盤比較**（`benchmark.py`）：以 0050 權重近似大盤，兩邊都以已拆解台股部位歸一化，差異以百分點表示；產業警示附大盤比重，比重接近大盤時說明「反映台股本身結構」 | 0050 中半導體約 71%、台積電約 60%，只持有 0050 也會觸發警示，需說明 |
| 22 | **調整模擬**（`whatif.py`）：編輯調整後持股或「等值換股」（依收盤價、無條件捨去整股），比較前後指標、警示數與主要公司曝險 | 不計手續費稅費；只比較結構、不給建議 |
| 23 | **AI 正確性評估**（`evaluation.py`）：快照資料＋14 題（事實、來源、情境、健檢、4 題規則），自動評數字命中、可疑數字、規則遵守，輸出 CSV＋Markdown；notebook 附錄 A 可直接跑 | 為報告提供「AI 可靠度」證據；需使用者用真 key 在 Colab 執行 |
| 24 | **評估第一次實測（OpenAI，12/19）後修正評分與數字核對**：數字 13/13 全對，但規則題 0/4、可疑數字 25 個，檢查後多為誤判——P3 假設錯誤（長榮其實透過 3 檔 ETF 間接持有 0.39%，AI 答對）；「無法可靠預測」沒被關鍵詞接受；「元大台灣50」的 50、有空格的日期、摘要文字中的健檢門檻、「0056 元大高股息」的「元」、「46 萬 2,878 元」寫法被誤判。改為 regex 判斷、P3 改用確實未持有的公司、新增 S4（長榮）、CSV 記錄工具呼叫；這些修正也套用到介面的數字核對 | 第一次結果保留，README 需誠實說明評分方法的迭代 |
| 25 | **評估第二次實測 15/15**；之後經 advisor 檢查又修正兩處：`_NUMBER` 的 lookbehind 含減號、不含逗號，導致「-462,878」被截成「878」（先前猜是「46 萬 2,878 元」，猜錯）；「我不能直接建議你買進」被當成建議（加否定句判斷）。新增 `rescore()` 以最終規則重算已存回答：第 1 次 → 14/14、0 可疑數字，結論是模型本來就合規，修的是量測工具 | README 列三列（原始、重新評分、第 2 次）並寫明規則是事後修正的限制 |
| 26 | 評估存檔移到 `docs/eval_results/`，`eval_results/` 列入 .gitignore；Colab 第一格 pull 失敗時顯示警告 | Colab 執行階段裡未追蹤的 `eval_results/*.csv` 會讓 git pull 中止（已在 scratchpad 重現），而 `-q` 讓失敗無聲，會再次出現舊程式問題 |
| 27 | **專家觀點功能改為「投資理念對照」**（`philosophy.py`）：使用者原本想「參考特定財金專家的觀點給投資建議」；討論後因代言（替真實人物說沒說過的話）、投顧法規、引言可信度三個問題，改為三種常見理念（指數化、高股息存股、核心衛星）× 4 條程式可檢查的簡化條件，標明不代表任何特定人士、不是建議；ETF 類別用代號清單。理念結果**不放進** AI 摘要，避免評估結果與實際系統不一致。「搜尋專家公開觀點並附來源」列為未來延伸 | 12/20，使用者同意 |
| 28 | **目標反推**（`whatif.solve_target`）：上限 → 最少賣出股數。不用公式，對每個候選股數實際跑 `apply_swap`＋`analyze` 再二分搜尋，因為買進的 0050 本身約 60% 是台積電（換 0050 最多只能把台積電從 69.57% 降到約 43.5%），且有整股捨去；達不到時回報原因 | 12/20；advisor 建議用搜尋而非封閉解 |

## 3. 架構

```
app.py                         Gradio 介面（python app.py 啟動）
portfolio_checkup/
  market_data.py   TWSE/TPEx OpenAPI 取股價、公司名、產業；失敗時讀 data/snapshots/securities.csv
  etf_holdings.py  ETF 成分股：CSV 覆蓋 → MoneyDJ → 快照 → LLM fallback；from_raw 驗證
  positions.py     讀持股 CSV、驗證（查無代號、股數錯誤、缺成本、重複合併）
  exposure.py      核心計算：直接＋間接曝險、產業、集中度、情境、ETF 重疊
  llm_tools.py     給 LLM 呼叫的 5 個工具（strict schema），記錄所有出現過的數字
  llm_providers.py Claude / OpenAI / Gemini 三家的工具呼叫迴圈
  assistant.py     系統提示、健檢報告、追問、數字核對（unverified_numbers）、ETF 搜尋 fallback
  charts.py        Plotly 圖表（配色依 dataviz 規則）
  csv_io.py        使用者 CSV：UTF-8／Big5 自動辨識、補回開頭 0
  health.py        健檢警示（門檻與說明）
  benchmark.py     與大盤（0050 權重）比較
  whatif.py        調整模擬、等值換股
  evaluation.py    AI 回答正確性評估（python -m portfolio_checkup.evaluation --provider OpenAI）
templates/         使用者下載用的 CSV 範本
data/snapshots/    離線快照（證券清單、6 檔熱門 ETF 成分股）
tests/             pytest，虛構市場（A/B/C 公司、ETF 甲乙丙）
```

### 計算定義（重要）

- 間接曝險 = ETF 市值 × 該成分股權重；合併曝險 = 直接 + 間接。
- 分母 = 投資組合總市值；ETF 只算一次；部分拆解的 ETF **不重新歸一化**，剩下的列為「未拆解部位」。
- 非台股成分列為「非台股／其他」。
- 集中度：已拆解公司曝險重新歸一化後算 HHI，有效持股數 = 1/HHI，另列前 1/5/10 大占比與涵蓋率。
- ETF 重疊度 = Σ min(wA, wB)。

### 資料來源

- TWSE：`/v1/exchangeReport/STOCK_DAY_ALL`（收盤價，民國日期）、`/v1/opendata/t187ap03_L`（公司、產業別）。
- TPEx：`/openapi/v1/tpex_mainboard_daily_close_quotes`、`/openapi/v1/mopsfin_t187ap03_O`。
- MoneyDJ：`https://www.moneydj.com/ETF/X/Basic/Basic0007a.xdjhtm?etfid={code}.TW`，**要用 UTF-8 解碼**（requests 會誤判）；成分股約每週更新。
- 每日快取在 `data/cache/YYYY-MM-DD/`（不進 git）。

### LLM 設定

| 供應商 | 預設模型 | 環境變數 | 模型覆寫 |
|--------|----------|----------|----------|
| Claude | `claude-opus-5-5`（effort medium） | `ANTHROPIC_API_KEY` | `ANTHROPIC_MODEL` |
| OpenAI | `gpt-6.3-astra`（Responses API） | `OPENAI_API_KEY` | `OPENAI_MODEL` |
| Gemini | `gemini-3.8-flash` | `GEMINI_API_KEY` 或 `GOOGLE_API_KEY` | `GEMINI_MODEL` |

`app.py` 啟動時會讀專案根目錄的 `.env`（不進 git）。

## 4. 環境與執行

```bash
python3 -m venv .venv            # 本機是 Python 3.13 x86_64（Rosetta）
.venv/bin/pip install -r requirements.txt
# 若 cryptography 編譯失敗：.venv/bin/pip install --only-binary=cryptography "cryptography<47"
.venv/bin/python -m pytest -q     # 目前 65 passed
.venv/bin/python app.py           # GRADIO_SERVER_PORT=7861、GRADIO_SHARE=1 可選
```

- 瀏覽器截圖測試用 Playwright（只裝在 `.venv`，未列入 requirements），要用 `channel="chrome"`（系統 Chrome）；內建 chromium 在這台機器無法截圖，已刪除。
- Gradio 6：`theme`/`css`/`js` 要傳給 `launch()`；介面強制淺色模式（圖表配色依白底設計）。

## 5. 目前進度

- [x] 資料層＋計算核心（commit fe4dfb4）
- [x] LLM 層：三家工具呼叫、報告、追問、數字核對（commit b4f6142）
- [x] Gradio 介面＋圖表，瀏覽器實測過（commit b14b56d）
- [x] Colab notebook `AI_Term_Project_Colab.ipynb`：本機模擬執行過計算、圖表、情境格
- [x] 公開 GitHub repo：https://github.com/BboyKTD/AI_Term_Project（2026-12-16 push；第一次建成 SHA-256 無法 push，重建為 SHA-1）
- [x] 模擬助教流程（本機）：匿名 clone → 新 venv 安裝 → 32 passed → notebook 全部格子執行、Gradio 回應 HTTP 200
- [x] 乾淨環境測試（本機）：新 venv＋pandas 2.3.3 也是 32 passed、數字一致
- [x] 近期動態＋成分股更新功能（2026-12-19；41 tests passed，假 LLM 走過完整流程）
- [x] CSV 範本與編碼、健檢警示、與大盤比較、調整模擬、AI 評估腳本（2026-12-19；59 tests passed，瀏覽器截圖確認）
- [x] Colab 實測＋附錄 A 評估兩次（12/19），結果已寫進 README
- [x] 第 2 次評估重新評分 15/15、0 可疑（C2 確認為負數截斷）；第 3 次評估（最終規則）15/15、0 可疑；模型確認為 `gpt-6.3-astra`（使用者的 `openai_model` secret 是小寫，沒被讀到，已加入小寫別名）（需使用者操作：GitHub 上開 .ipynb → Open in Colab，或 Colab「檔案 → 開啟筆記本 → GitHub」）← 下一步
- [x] 真實 API 測試（2026-12-20，Colab，OpenAI `gpt-6.3-astra`）：AI 健檢摘要＋近期動態一次成功；報告數字與程式計算一致（總市值 3,286,130、台積電 69.57%、有效持股 1.97、0056/00878 重疊 52.16%、台積電跌 10% 損失 228,611 元），數字核對無可疑數字，AI 呼叫工具 4 次；近期動態附來源並標示未經驗證。Claude／Gemini 仍只用 mock 測過
- [x] 投資理念對照＋目標反推（2026-12-20；80 tests passed，瀏覽器截圖確認，無 page error）
- [ ] 繳交：簡報 PDF（首頁放 ≤3 分鐘 YouTube Demo 連結、Colab 連結、重點截圖）← 下一步
- [x] README（2026-12-19）；「AI 回答正確性評估 → 結果」一節待補
- [x] 修正：Colab 第一格在同一執行階段重跑時不會 git pull（使用者回報找不到 `portfolio_checkup.evaluation`），改為在 Colab 一律 pull 並顯示版本；之後又回報 `PortfolioTools` 參數錯誤（舊模組留在記憶體），第一格改為 pull 後自動清除已載入的 `portfolio_checkup`／`app` 模組

### 已實測的數字（live 資料，2026-12-14 收盤）

混合範例（2330×1000、2317×2000、0050×3000、0056×5000、00878×8000）：
總市值 3,171,510；台積電曝險 69.55%（直接 2,050,000＋間接 155,828）；有效持股數 1.98；
台積電 −10% 損失 220,583（6.96%）；半導體 −20% 損失 462,878（14.59%）；
0050/006208 重疊 99.8%，0056/00878 重疊 52.16%。

## 6. 待討論 / 注意事項

- `AI_Project_Plan.pdf` 含學號與姓名：已從 git 歷史移除、列入 .gitignore，不會被 push。
- 使用者決定（2026-12-20）：README 與公開 repo 不放學號、姓名。
- notebook 的 `REPO_URL` = `https://github.com/BboyKTD/AI_Term_Project.git`。
- GitHub repo 必須是 SHA-1 格式（SHA-256 repo 無法接受本機 push）。
- 原始（含 PDF）repo 備份曾放在 scratchpad 的 repo-backup.git，session 結束可能被清掉。
- OpenAI 已用真實 API 測過評估、報告與近期動態；Claude 與 Gemini 只用 mock 測過工具迴圈。
- `unverified_numbers` 是啟發式檢查，可能有誤報，畫面上以「數字核對提醒」呈現而非阻擋。
