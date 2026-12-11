# torchnetaug 聚焦實驗計畫

**繁體中文** | [English](experiment_plan.en.md)

日期：2026-12-11。狀態：已完成 seed 0 單 seed 執行（Colab L4，見第 8 節）。先前的實驗結果見 [experiments.md](experiments.md)，改善方向見 [audit_and_improvements.md](audit_and_improvements.md)，術語見 [glossary.md](../reference/glossary.md)。

## 1. 重點

1. **範圍：** 實際執行 CIFAR-100、MobileNetV2 0.35（總步幅 8）、8 種設定，固定 seed 0 共 8 次訓練（Colab L4、fp16），不進入第 2 階段。
2. **同時間對照勝出：** `baseline_long`（110 epoch、18.80 分鐘）達到 71.87% 測試準確率，高於所有 NetAug 與原位蒸餾設定。
3. **純 NetAug 表現：** `inner_nosort` 為 70.68%（比 40 epoch `baseline` 高 0.27 個百分點），`inner_l1` 為 70.33%；加寬所有可增強群組或用 BN γ 排序都降到 68.71% 到 69.70%。
4. **原位蒸餾表現：** `distill` 達到 71.02%（比 40 epoch `baseline` 高 0.61 個百分點，比 `inner_l1` 高 0.69 個百分點），但耗時 29.14 分鐘，仍比 `baseline_long` 低 0.85 個百分點。
5. **統計邊界：** 本次只跑 seed 0，無法計算第 5 節的 95% 信賴區間，因此僅作單 seed 觀察，維持 [README.md](../../README.md) 既有結論不變。

```mermaid
flowchart LR
    S0["第 0 階段<br/>Colab 冒煙測試與計時"] --> S1["第 1 階段<br/>8 種設定 × 3 個 seed"]
    S1 --> D{"有設定通過<br/>篩選規則？"}
    D -- "有" --> S2["第 2 階段<br/>最多 2 種設定補到 8 個 seed"]
    D -- "沒有" --> W["更新文件<br/>結論維持"]
    S2 --> W2["更新文件<br/>依第 5 節判定結論"]
```

## 2. 根據

先前的診斷（2026-11-29）沒有找到實作錯誤，但指出 4 個不適合的預設設定。這份計畫逐項檢查它們。

| 先前的設定 | 觀察 | 這份計畫的設定 |
|---|---|---|
| 加寬並排序所有可增強群組 | 排序分類器前的群組會把 538 個通道移入 base 模型，base 模型輸出改變 0.582；只排序 inner 群組時只改變 5.25e-6 | 只加寬並排序 inner 群組，並保留「所有可增強群組」設定作為對照 |
| 保留 base 模型權重，只初始化新通道 | 新通道的權重標準差較小，通道排序沒有移動任何通道 | 最大寬度網路整體重新初始化（`--init max`） |
| 全程排序，或完全不排序 | 先前沒有測試只在訓練前段排序的排程 | warmup 後每 5 個 epoch 排序一次，最後 25% 的 epoch 不排序 |
| 總步幅 32 的 MobileNetV2 | 32×32 輸入最後只剩 1×1，baseline 只有 41.6% | 總步幅 8，最後的特徵圖是 4×4 |

## 3. 設定

共同配方：40 epoch、batch 128、Nesterov SGD、lr 0.1 cosine、warmup 5 epoch、weight decay 5e-4、label smoothing 0.1、fp16 autocast。執行腳本是 `examples/run_colab_suite.sh`，括號內是腳本中的名稱。

| 設定 | 方法 | 加寬範圍 | 通道排序 | 本機每 epoch（分鐘） |
|---|---|---|---|---|
| baseline（`baseline`） | 只訓練 base 模型 | 無 | 無 | 0.13 |
| 長 baseline（`baseline_long`） | 只訓練 base 模型，110 epoch | 無 | 無 | 0.13 |
| NetAug inner（`inner_nosort`） | NetAug | inner 群組 | 無 | 0.36 |
| NetAug inner + L1 排序（`inner_l1`） | NetAug | inner 群組 | inner 群組，L1 重要度 | 0.36 |
| NetAug inner + BN γ 排序（`inner_gamma`） | NetAug | inner 群組 | inner 群組，BN γ 絕對值 | 0.36 |
| NetAug 全部（`all_nosort`） | NetAug | 所有可增強群組 | 無 | 0.39 |
| NetAug 全部 + L1 排序（`all_l1`） | NetAug | 所有可增強群組 | 所有可增強群組，L1 重要度 | 0.39 |
| 原位蒸餾（`distill`） | 三明治取樣加 KL 原位蒸餾 | inner 群組 | inner 群組，L1 重要度 | 0.63 |

原位蒸餾每步訓練 3 個網路。最大寬度網路用標籤。base 模型與 1 個隨機增強網路用最大寬度網路的輸出（溫度 2.0）。base 模型另外加上標籤 loss，權重 0.5。

## 4. 比較

每個比較都用同一個 seed 的配對差異，指標是 base 模型的測試準確率。

| 比較 | 回答的問題 |
|---|---|
| `inner_nosort` 對 `baseline` | 只加寬 inner 群組的 NetAug 有沒有增益？ |
| `inner_l1`、`inner_gamma` 對 `inner_nosort` | 通道排序有沒有幫助？哪一種重要度較好？ |
| `all_nosort`、`all_l1` 對 `inner_nosort`、`inner_l1` | 加寬與排序所有可增強群組是否比只處理 inner 群組差？ |
| `distill` 對 `inner_l1` | KL 原位蒸餾是否比 NetAug 的增強 loss 好？ |
| 每種設定對 `baseline_long` | 相同 GPU 時間下，NetAug 是否比多訓練 baseline 好？ |

## 5. 判讀規則

這些規則在執行前決定，之後不更改。`examples/summarize_suite.py` 會印出每種設定的判讀結果。

1. **判讀。** 配對差異的 95% 信賴區間（t 分布）下限大於 0：「有增益」。上限小於 +0.5 個百分點：「沒有實質增益」。其他：「無法判定」。這和 [experiments.md](experiments.md) 的規則相同。第 4 節的消融比較也用這條規則，但不影響第 2 階段的選擇。
2. **篩選（3 個 seed）。** 對 `baseline` 的判讀是「有增益」，或是「無法判定」且平均配對差異至少 +0.3 個百分點：這個設定進入第 2 階段。最多選平均最高的 2 種設定。
3. **確認（8 個 seed）。** 第 2 階段把選中的設定、`baseline` 與 `baseline_long` 補到 8 個 seed。結論只用 seed 3 到 7 判讀，因為 seed 0 到 2 已用來選擇設定。8 個 seed 的結果也一起列出。
4. **結論。** 一種設定對 `baseline` 與 `baseline_long` 都是「有增益」：結論改為「NetAug 在這個範圍有效」。只對 `baseline` 有增益：結論是「有增益，但不如把相同時間用來多訓練 baseline」。
5. **其他情況。** [README.md](../../README.md) 的結論維持不變，文件只補上這組實驗的結果。

## 6. 用量

本機時間是執行腳本第 2 個 epoch 的實測時間（RTX 3060 Ti、fp16），不含載入資料與評估的固定時間。T4 的時間用先前 TinyResNet 的實測比值估計，T4 約慢 1.8 倍。第 0 階段會在 T4 上量每種設定 1 個 epoch 的時間，再更新這張表。

`baseline_long` 的 epoch 數是 40 乘上 NetAug inner 與 baseline 每 epoch 時間的比值，取到 10 的倍數。本機的比值是 2.8，所以是 110。第 0 階段在執行實驗的機器上重新量這個比值。

| 階段 | 內容 | 本機 | Colab T4（估計） |
|---|---|---|---|
| 0 | 冒煙測試與每種設定 1 個 epoch 的計時 | 5 分鐘 | 10 到 15 分鐘 |
| 1 | 8 種設定 × 3 個 seed | 約 6 小時 | 11 到 13 小時 |
| 2 | 最多 2 種設定加 2 個 baseline，再跑 5 個 seed | 4 到 7 小時 | 7 到 15 小時 |

- 每個 seed 的 8 次訓練在本機約 2 小時，在 T4 約 3.6 到 4.3 小時。
- 原位蒸餾的 GPU 時間約為 baseline 的 4.9 倍（本機）或 4.0 倍（Colab L4）。它進入第 2 階段時，另外加一個 200 epoch 的 baseline 作為相同時間的對照（`LONG_EPOCHS=200`）。
- 實際執行改用 Colab L4（fp16）。第 0 階段實測第 2 個 epoch 耗時：`baseline` 10.4 秒（0.17 分鐘）、`netaug` inner 與 all 皆 28.9 秒（0.48 分鐘）、原位蒸餾 41.8 秒（0.70 分鐘）。比值 2.78 對應 `LONG_EPOCHS=110`，seed 0 全部 8 次訓練實測共 153.40 分鐘（約 2.56 小時）。
- 同一個比較的所有設定必須在同一種 GPU 與同一種 autocast 精度下執行。

## 7. 執行方式

```mermaid
flowchart TD
    A["建立 Colab T4 工作階段"] --> B["取得程式碼並安裝套件"]
    B --> C["上傳 CIFAR-100 並檢查 MD5"]
    C --> D["冒煙測試：3 種方法各 1 個 epoch"]
    D --> E["在虛擬機背景執行 run_colab_suite.sh"]
    E --> F["每 10 分鐘下載結果檔"]
    F --> G{"套件完成，或<br/>工作階段被回收？"}
    G -- "完成" --> H["停止工作階段<br/>執行 summarize_suite.py"]
    G -- "被回收" --> A
```

- 結果檔是 `runs/colab/focused_suite.jsonl`。冒煙測試與計時要寫到別的檔案。執行腳本會跳過結果檔中已完成的訓練，所以工作階段被回收後可以接著跑。
- 腳本依 seed 的順序執行：先完成 seed 0 的 8 種設定，再跑 seed 1。中斷時仍有完整的配對資料。
- Colab 免費額度沒有固定的重置時間。T4 無法配置時，備案是在本機分批執行，每批 1 個 seed。同一個 seed 的 8 次訓練必須在同一台機器上完成，本機結果寫到另一個結果檔。
- `ARMS`、`SEEDS`、`EPOCHS`、`LONG_EPOCHS` 環境變數可以選擇設定、seed 與 epoch 數。例如第 2 階段：

```bash
SEEDS="3 4 5 6 7" ARMS="baseline baseline_long inner_l1" bash examples/run_colab_suite.sh
```

## 8. 實測結果（seed 0，Colab L4）

實際收尾執行固定 `SEEDS="0"`、`AMP=fp16`、`LONG_EPOCHS=110`，資料存於 `runs/colab/focused_suite.jsonl`（8 筆完整紀錄）。因為只有 1 個 seed，`examples/summarize_suite.py` 無法計算 95% 信賴區間（判讀欄為 `n/a`），以下列出同 seed 差值供方向判讀。

| 設定 | epoch | 測試準確率（%） | 訓練準確率（%） | 耗時（分鐘） | 對 `baseline` | 對 `baseline_long` | 匯出 ×2 / ×3（%） |
|---|---|---|---|---|---|---|---|
| `baseline` | 40 | 70.41 | 86.01 | 6.83 | +0.00 | −1.46 | — |
| `baseline_long` | 110 | **71.87** | 96.39 | 18.80 | +1.46 | +0.00 | — |
| `inner_nosort` | 40 | 70.68 | 86.60 | 19.98 | +0.27 | −1.19 | 71.05 / 70.96 |
| `inner_l1` | 40 | 70.33 | 86.90 | 19.36 | −0.08 | −1.54 | 71.26 / 71.36 |
| `inner_gamma` | 40 | 68.71 | 83.51 | 19.49 | −1.70 | −3.16 | 70.04 / 69.88 |
| `all_nosort` | 40 | 69.57 | 84.53 | 19.99 | −0.84 | −2.30 | 70.96 / 70.84 |
| `all_l1` | 40 | 69.70 | 85.26 | 19.81 | −0.71 | −2.17 | 70.90 / 71.37 |
| `distill` | 40 | 71.02 | 85.39 | 29.14 | +0.61 | −0.85 | 71.71 / 72.52 |

消融差值（seed 0，百分點）：

| 比較 | 差值（百分點） | 觀察 |
|---|---|---|
| `inner_l1` 對 `inner_nosort` | −0.35 | inner 群組加 L1 排序沒有高於不排序 |
| `inner_gamma` 對 `inner_nosort` | −1.97 | BN γ 排序顯著拉低 base 模型準確率 |
| `inner_gamma` 對 `inner_l1` | −1.62 | BN γ 排序不如 L1 排序 |
| `all_nosort` 對 `inner_nosort` | −1.11 | 加寬所有可增強群組不如只加寬 inner 群組 |
| `all_l1` 對 `inner_l1` | −0.63 | 加寬並排序所有群組仍低於只處理 inner 群組 |
| `distill` 對 `inner_l1` | +0.69 | 原位蒸餾提高 base 與 ×3 寬模型準確率，但算力成本最高 |

總結：修正步幅 8 把 baseline 從 41.61% 提高到 70.41%，只加寬 inner 群組也確實避免外層通道干擾，但把相同 GPU 時間用來多訓練 baseline（110 epoch，18.80 分鐘，71.87%）仍高於所有 NetAug 與原位蒸餾設定。本專案維持 [README.md](../../README.md) 既有結論。
