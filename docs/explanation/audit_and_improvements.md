# 程式碼稽核、官方差異與改善方向分析

**繁體中文** | [English](audit_and_improvements.en.md)

本文件整理 `torchnetaug` 的程式碼終檢結果、與 MIT HAN Lab 官方 `tinyml` 實作的深層差異，以及針對 CIFAR 實驗無顯著增益與 MobileNetV2 退化的改善方向評估（含原位蒸餾 KL Loss 分析）。

## 重點

1. **程式碼正確**：靜態檢查與自動化測試全部通過，沒有發現違反論文定義的重大錯誤（第 1 節）。
2. **速度瓶頸**：NetAug 每步比 baseline 慢 2.6 到 4.3 倍，瓶頸是寬網路的 GPU 計算量（第 1 節）。
3. **官方差異**：影響訓練效果最大的是兩階段排程、分開的倍數清單、整體初始化與 BN 統計策略（第 2 節）。
4. **原位蒸餾**：必須搭配三明治取樣規則，不能單獨取代隨機取樣（第 3 節）。
5. **下一步**：在相同 GPU 時間下，比較原位蒸餾與延長 baseline 訓練的準確率（第 4 節）。

## 1. 程式碼缺陷終檢

審查範圍為 `src/torchnetaug/` 與 `examples/`。靜態檢查（`uvx ruff check src examples tests`、`uvx ty check`）與自動化測試（`uv run pytest`）全部通過，套件核心沒有發現違反論文定義的重大實作錯誤。

稽核確認的次要問題與設計邊界如下：

| 層級 | 位置 | 現象與影響 | 分類 |
|---|---|---|---|
| 靜態檢查 | `tests/test_standards.py:11` | 透過執行期 `sys.path.insert` 匯入 `check_standards`，導致 `ty check` 找不到模組。已在 `pyproject.toml` 加入 `extra-paths = ["scripts"]` 修正。 | 已修正 |
| 初始化尺度 | `src/torchnetaug/netaug.py:250-265` | `_widen()` 以最大寬度 `in_max` 初始化動態層，再把原本用 `in_base` 初始化的權重複製到前段。新增通道的權重標準差因此比 base 通道小約 `sqrt(max_mult)` 倍，造成 TinyResNet 排序時幾乎不會把新通道換進 base（39 次排序僅 0 到 4 個）。 | 設計邊界（可用 `--init max` 覆寫） |
| 單階段取樣 | `src/torchnetaug/netaug.py:181-188, 391-409` | 所有可增強群組共用同一份 `width_mults`。後續已補上 `netaug_step(..., sample_scope="inner")` 與 `inner_only_graph()`，可在後半段或全程固定外層群組。 | 已由輔助函式支援 |
| DDP 同步 | `src/torchnetaug/train.py:132`、`src/torchnetaug/netaug.py:809-822` | `netaug_step` 會解開 `.module`，但取樣同步仰賴外部傳入同 seed 的 `random.Random`，`sort_channels` 也未跨行程廣播排列，且未在多卡實測。 | 待核驗限制 |
| 支援層與追蹤 | `src/torchnetaug/graph.py:438-473` | 僅加寬 `nn.Conv2d`（dense 與 depthwise）、2D 輸入的 `nn.Linear` 與 BatchNorm；其他層與動態控制流保守固定寬度，不會算錯但會縮小增強範圍。 | 設計邊界 |

### 每步算力瓶頸實測

本地 CUDA GPU 上以 MobileNetV2 寬度 0.35（batch 128、32×32）實測 20 步平均耗時：

- `baseline`：10.12 ms / step
- `netaug_step`：43.64 ms / step（4.31 倍）
- 純寬度切換（`set_base` + `set_random` + `set_base`）：2.56 ms / step（僅佔 5.9%）

結論：本環境中 NetAug 比 baseline 慢 2.6 到 4.3 倍，瓶頸是寬網路的 GPU 前反向計算量，不是 Python 包裝層開銷。論文報告的 +16.7% 來自 16 GPU ImageNet 環境，當時資料載入與通訊佔比較高，且官方寬度上限較小（2.6 倍）。

## 2. 與官方實作的關鍵差異

20 項逐行對照見 [official_diff.md](../reference/official_diff.md)。就訓練效果而言，最影響行為的四項配方與結構差異如下：

1. **兩階段增強排程**：官方在後半段（`stop_aug_w_epoch: 75`）固定外層寬度為最小、只繼續抽樣 inverted block 的 expand ratio，並停止排序；本專案實驗預設全程對所有群組抽樣寬度。
2. **分離的寬度與 expand 倍數清單**：官方為外層寬度與 expand ratio 分開設定清單（例如 `tinymbv2.sh` 用 `[1.0, 1.8, 2.6]` 與 `[1.0, 1.6, 2.2, 2.8]`）；本套件所有群組共用同一組 `width_mults`。
3. **最大網路整體初始化**：官方直接對最大增強網路套用 `kaiming_uniform`；本套件預設保留原模型權重於前段，僅新增通道以最大寬度初始化（實驗需額外加 `--init max`）。
4. **BN 統計更新策略**：官方在增強前向也會更新 running stats，並在每個 epoch 驗證前重校正；本套件預設在增強前向停更 running stats（`update_bn_in_aug=False`），減少對 base 統計值的污染。

## 3. 改善方向與 KL Loss 原位蒸餾評估

### 額外監督訊號是否應改用 KL Loss？

**先釐清方法定位**：NetAug 原論文（[arXiv:2110.08890](https://arxiv.org/abs/2110.08890)）的額外監督訊號是**雙硬標籤聯合損失** `L(base, y) + alpha * L(aug, y)`，本身不含 KL 散度。把寬網路的軟輸出透過 KL 散度蒸餾給 base 網路，在文獻上屬於 Universally Slimmable Networks（[arXiv:1903.05134](https://arxiv.org/abs/1903.05134)）與 BigNAS（[arXiv:2003.11142](https://arxiv.org/abs/2003.11142)）提出的**原位蒸餾（Inplace Distillation）**。

**初始權重梯度探測（MobileNetV2 寬度 0.35，CUDA）**：

| 額外梯度來源 | 與 base 梯度的餘弦相似度 | 與 base 梯度的長度比 | 行為判讀 |
|---|---|---|---|
| 隨機寬網路硬標籤損失（現行 NetAug） | 0.055 | 1.36 | 初期以高振幅朝近乎正交方向拉扯 base 權重，易造成 MobileNetV2 不穩定 |
| 最大寬度網路 KL 散度（原位蒸餾） | −0.029 | 0.06 | 初期最大網路輸出接近均勻分布，KL 梯度極小，不會暴力破壞 base 權重 |

**關鍵限制**：原位蒸餾**不能單獨替換**現行的隨機取樣，必須搭配**三明治取樣規則（Sandwich Rule）**。原因如下：

- 本專案實驗顯示，逐群組隨機取樣時匯出的 ×3 寬模型比單獨訓練低 7.0 到 20.5 個百分點（見 [experiments.md](experiments.md#43-匯出的寬模型)）。
- 如果寬網路本身訓練不足，其軟目標就缺乏有效暗知識，KL 散度只會傳遞雜訊或幾乎無訊號。
- 引入三明治取樣規則（每步固定訓練最大網路 + 最小網路 + 隨機子網路）可讓最大網路收斂為可靠教師，但每步算力成本會從 2 次前反向升至 3 次以上。

### 四條改善路線比較

| 路線 | 核心改動 | 解決的問題 | 算力代價 | 主要風險 |
|---|---|---|---|---|
| 1. 對齊官方兩階段配方 | 分離 `inner` 與外層寬度排程、後半段停止外層寬度增強、加入 label smoothing 與 150 epoch 長訓 | 驗證現行負面結果是否源於短訓與單階段配方差異 | 中（與現行 NetAug 相當，後半段更快） | 在 32×32 CIFAR 與小型 ResNet 上仍可能無增益 |
| 2. 原位蒸餾 + 三明治取樣 | 最大網路吃硬標籤，base 與隨機子網路吃最大網路的 KL 軟目標（`stop_gradient`） | 緩解 MobileNetV2 梯度衝突，並把寬路徑容量轉成明確軟目標監督 | 高（每步至少 3 次前反向） | 已偏離純 NetAug 定義，訓練時間大幅增加 |
| 3. NetAug + 外部教師蒸餾 | 保留硬標籤 NetAug，另加已收斂外部大模型的溫度縮放 KL 散度 | NetAug 論文 Table 2 已證明兩者互補可疊加增益 | 高（需額外預訓練教師前向推論） | 需先準備高準確率外部教師，且論文顯示 KD 可能傷害下游遷移任務 |
| 4. 縮小問題範圍重驗架構 | 調整 MobileNetV2 在 32×32 輸入的初始步幅，或改在 ImageNet / 高解析度資料集驗證 | 排除總步幅 32 壓縮至 1×1 特徵圖造成的架構失配 | 依資料集規模而定 | 單機 8 GB 顯示卡難以負擔完整 ImageNet 150 epoch |

## 4. 建議的下一步討論順序

1. 本專案已實作 `inplace_distill_step()` 與總步幅 8 的 MobileNetV2，並在 [experiment_plan.md](experiment_plan.md) 完成 seed 0 的 8 組對照實驗。
2. 實測結果顯示 `distill` 在 29.14 分鐘達到 71.02%，高於 40 epoch baseline（70.41%），但同時間預算的 110 epoch `baseline_long` 只花 18.80 分鐘就達到 71.87%，結論維持不變。
