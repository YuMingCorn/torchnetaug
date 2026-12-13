# torchnetaug 聚焦實驗協議

**繁體中文** | [English](experiment_plan.en.md)

日期：2026-12-11（執行），2026-12-13（收尾歸檔）。本文件保留步幅 8 MobileNetV2 聚焦實驗的事前協議、實驗組設計、判讀規則與執行方式。完整實測數據與圖表見 [experiments.md 第 5 節](experiments.md#5-步幅-8-mobilenetv2-聚焦實驗seed-0colab-l4)，改善分析見 [audit_and_improvements.md](audit_and_improvements.md)，術語見 [glossary.md](../reference/glossary.md)。

## 1. 重點

1. **這份協議已隨專案收尾歸檔。** 我們在 Colab L4（fp16）完成 seed 0 全部 8 個實驗組，不進入第 2 階段。
2. **協議鎖定 4 項先前不適合的預設設定。** 調整包含步幅 8 MobileNetV2、只加寬 inner 群組、最大寬度網路整體初始化，以及前段定期排序。
3. **等時 baseline 作為算力基準。** `baseline_long` 依第 0 階段實測每 epoch 耗時比值定為 110 epoch，用來比較相同 GPU 時間下的準確率。
4. **判讀規則在執行前固定。** `examples/summarize_suite.py` 依 95% 信賴區間自動印出判讀，單 seed 執行輸出 `n/a`。
5. **實測結果全部移至統一實驗報告。** 數據、消融差值與 `focused_suite.png` 見 [experiments.md 第 5 節](experiments.md#5-步幅-8-mobilenetv2-聚焦實驗seed-0colab-l4)，結論維持 [README.md](../../README.md) 不變。

```mermaid
flowchart LR
    S0["第 0 階段<br/>Colab 冒煙測試與計時"] --> S1["第 1 階段<br/>8 個實驗組 × 3 個 seed"]
    S1 --> D{"有實驗組通過<br/>篩選規則？"}
    D -- "有" --> S2["第 2 階段<br/>最多 2 個實驗組補到 8 個 seed"]
    D -- "沒有" --> W["更新文件<br/>結論維持"]
    S2 --> W2["更新文件<br/>依第 5 節判定結論"]
```

## 2. 根據

2026-11-29 的診斷沒有找到實作錯誤，但指出 4 個不適合的預設設定。這份協議逐項檢查它們。

| 先前的設定 | 觀察 | 這份協議的設定 |
|---|---|---|
| 加寬並排序所有可增強群組 | 排序分類器前的群組會把 538 個通道移入 base 模型，輸出改變 0.582；只排序 inner 群組只改變 5.25e-6 | 只加寬並排序 inner 群組，並保留全部可增強群組實驗組作為對照 |
| 保留 base 模型權重，只初始化新通道 | 新通道權重標準差較小，通道排序沒有移動任何通道 | 最大寬度網路整體重新初始化（`--init max`） |
| 全程排序，或完全不排序 | 先前未測只在訓練前段排序的排程 | warmup 後每 5 個 epoch 排序一次，最後 25% 的 epoch 不排序 |
| 總步幅 32 的 MobileNetV2 | 32×32 輸入最後只剩 1×1，baseline 只有 41.61% | 總步幅 8，最後的特徵圖是 4×4 |

## 3. 實驗組

共同配方為 40 epoch、batch 128、Nesterov SGD、lr 0.1 cosine、warmup 5 epoch、weight decay 5e-4、label smoothing 0.1 與 fp16 autocast。執行腳本是 `examples/run_colab_suite.sh`，括號內為腳本使用的實驗組名稱。

| 實驗組 | 方法 | 加寬範圍 | 通道排序 | 本機每 epoch（分鐘） |
|---|---|---|---|---|
| baseline（`baseline`） | 只訓練 base 模型 | 無 | 無 | 0.13 |
| 等時 baseline（`baseline_long`） | 只訓練 base 模型，110 epoch | 無 | 無 | 0.13 |
| NetAug inner（`inner_nosort`） | NetAug | inner 群組 | 無 | 0.36 |
| NetAug inner + L1 排序（`inner_l1`） | NetAug | inner 群組 | inner 群組，L1 重要度 | 0.36 |
| NetAug inner + BN γ 排序（`inner_gamma`） | NetAug | inner 群組 | inner 群組，BN γ 絕對值 | 0.36 |
| NetAug 全部（`all_nosort`） | NetAug | 所有可增強群組 | 無 | 0.39 |
| NetAug 全部 + L1 排序（`all_l1`） | NetAug | 所有可增強群組 | 所有可增強群組，L1 重要度 | 0.39 |
| 原位蒸餾（`distill`） | 三明治取樣加 KL 原位蒸餾 | inner 群組 | inner 群組，L1 重要度 | 0.63 |

原位蒸餾每步訓練 3 個網路。最大寬度網路用標籤訓練。base 模型與 1 個隨機增強網路用最大寬度網路的輸出訓練（溫度 2.0），base 模型另加權重 0.5 的標籤 loss。

## 4. 比較

每個比較都使用同 seed 的配對差異，指標為 base 模型的測試準確率。

| 比較 | 回答的問題 |
|---|---|
| `inner_nosort` 對 `baseline` | 只加寬 inner 群組的 NetAug 有沒有增益？ |
| `inner_l1`、`inner_gamma` 對 `inner_nosort` | 通道排序有沒有幫助？哪一種重要度較好？ |
| `all_nosort`、`all_l1` 對 `inner_nosort`、`inner_l1` | 加寬與排序所有可增強群組是否比只處理 inner 群組差？ |
| `distill` 對 `inner_l1` | KL 原位蒸餾是否比 NetAug 的增強 loss 好？ |
| 每個實驗組對 `baseline_long` | 相同 GPU 時間下，NetAug 是否優於等時 baseline？ |

## 5. 判讀規則

以下規則在執行前固定，之後不更改。`examples/summarize_suite.py` 會依規則印出各實驗組的判讀。

1. **配對差異判讀。** 95% 信賴區間（t 分布）下限大於 0 判為「有增益」，上限小於 +0.5 個百分點判為「沒有實質增益」，其餘判為「無法判定」。這與 [experiments.md](experiments.md) 的規則相同，第 4 節消融比較也套用此規則但不影響第 2 階段篩選。
2. **第 1 階段篩選（3 個 seed）。** 對 `baseline` 判為「有增益」，或判為「無法判定」且平均配對差異至少 +0.3 個百分點時進入第 2 階段，最多選平均最高的 2 個實驗組。
3. **第 2 階段確認（8 個 seed）。** 將選中的實驗組、`baseline` 與 `baseline_long` 補到 8 個 seed。結論僅用 seed 3 至 7 判讀，因為 seed 0 至 2 已用於篩選。
4. **結論更新門檻。** 某實驗組同時對 `baseline` 與 `baseline_long` 判為「有增益」時，結論改為「NetAug 在這個範圍有效」。只對 `baseline` 有增益時，結論改為「有增益，但不如把相同時間用來訓練等時 baseline」。
5. **其他情況與實際收尾。** 若無實驗組達標或提前收尾，[README.md](../../README.md) 維持既有結論。實際執行在 Colab L4 完成 seed 0 後即收尾，未進入第 2 階段。

## 6. 用量

本機時間為腳本第 2 個 epoch 的實測時間（RTX 3060 Ti、fp16），不含資料載入與評估。T4 時間依先前 TinyResNet 實測比值估計，約慢 1.8 倍。`baseline_long` 的 epoch 數取 40 乘上 NetAug inner 與 baseline 每 epoch 時間比值，再取 10 的倍數。

| 階段 | 內容 | 本機 | Colab T4（估計） |
|---|---|---|---|
| 0 | 冒煙測試與每個實驗組 1 個 epoch 計時 | 5 分鐘 | 10 至 15 分鐘 |
| 1 | 8 個實驗組 × 3 個 seed | 約 6 小時 | 11 至 13 小時 |
| 2 | 最多 2 個實驗組加 2 個 baseline，再跑 5 個 seed | 4 至 7 小時 | 7 至 15 小時 |

- 單一 seed 的 8 次訓練在本機約 2 小時，在 T4 約 3.6 至 4.3 小時。
- 原位蒸餾的 GPU 時間約為 baseline 的 4.9 倍（本機）或 4.0 倍（Colab L4）。若進入第 2 階段，協議會另加 200 epoch baseline（`LONG_EPOCHS=200`）。
- 實際執行採用 Colab L4（fp16）。第 0 階段實測第 2 個 epoch 耗時：`baseline` 10.4 秒、`netaug` inner 與 all 皆 28.9 秒、原位蒸餾 41.8 秒。比值 2.78 對應 `LONG_EPOCHS=110`，seed 0 全部 8 次訓練共耗時 153.40 分鐘（2.56 小時）。
- 同一個比較的所有實驗組必須在同型 GPU 與相同 autocast 精度下執行。

## 7. 執行方式

```mermaid
flowchart TD
    A["建立 Colab GPU 工作階段"] --> B["取得程式碼並安裝套件"]
    B --> C["上傳 CIFAR-100 並檢查 MD5"]
    C --> D["冒煙測試：3 種方法各 1 個 epoch"]
    D --> E["在虛擬機背景執行 run_colab_suite.sh"]
    E --> F["每 10 分鐘下載結果檔"]
    F --> G{"聚焦實驗完成，或<br/>工作階段被回收？"}
    G -- "完成" --> H["停止工作階段<br/>執行 summarize_suite.py"]
    G -- "被回收" --> A
```

- 結果檔位於 `runs/colab/focused_suite.jsonl`。冒煙測試與計時寫入別的檔案。執行腳本會跳過結果檔中已完成的訓練，工作階段中斷後可直接續跑。
- 腳本依 seed 順序跑完 8 個實驗組，中斷時仍保有完整配對資料。
- 若 Colab 無法配置 GPU，備案為本機逐 seed 執行並寫入獨立結果檔，不可混用跨機器的配對資料。
- `ARMS`、`SEEDS`、`EPOCHS` 與 `LONG_EPOCHS` 環境變數可指定實驗組、seed 與 epoch 數。例如重跑 seed 0 並繪圖：

```bash
SEEDS="0" AMP=fp16 LONG_EPOCHS=110 bash examples/run_colab_suite.sh runs/colab/focused_suite.jsonl
uv run python examples/summarize_suite.py runs/colab/focused_suite.jsonl --plot docs/figures
```
