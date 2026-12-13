# 程式碼稽核、官方差異與改善方向分析

**繁體中文** | [English](audit_and_improvements.en.md)

本文件整理 `torchnetaug` 的程式碼稽核結果、與 MIT HAN Lab 官方實作（`tinyml`）的關鍵差異，以及原位蒸餾改善方向的最終評估。研究已於 2026-12-13 收尾，聚焦實驗實測見 [experiments.md 第 5 節](experiments.md#5-步幅-8-mobilenetv2-聚焦實驗seed-0colab-l4)，術語見 [glossary.md](../reference/glossary.md)。

## 重點

1. **核心實作符合論文定義。** 靜態檢查與自動化測試全數通過，未發現違反論文定義的重大錯誤（第 1 節）。
2. **速度瓶頸來自寬網路 GPU 計算量。** NetAug 每步比 baseline 慢 2.6 至 4.3 倍，寬度切換開銷僅占 5.9%（第 1 節）。
3. **四項官方配方差異最影響訓練。** 包含兩階段排程、分開的寬度倍數清單、最大寬度網路整體初始化與 BN running 統計值策略（第 2 節）。
4. **原位蒸餾必須搭配三明治取樣。** 單獨以 KL 散度取代隨機取樣無法提供可靠的軟目標（第 3 節）。
5. **收尾實驗確認等時 baseline 勝出。** 步幅 8 MobileNetV2（seed 0）上，110 epoch 等時 baseline（71.87%、18.80 分鐘）高於所有 NetAug 與原位蒸餾實驗組（第 4 節）。

## 1. 程式碼缺陷稽核

審查範圍涵蓋 `src/torchnetaug/` 與 `examples/`。`uvx ruff check src examples tests`、`uvx ty check` 與 `uv run pytest` 全數通過，未發現違反論文定義的重大實作錯誤。

稽核確認的次要項目與設計邊界如下：

| 層級 | 位置 | 現象與影響 | 分類 |
|---|---|---|---|
| 靜態檢查 | `tests/test_standards.py:11` | 執行期 `sys.path.insert` 匯入 `check_standards`，導致 `ty check` 找不到模組。已在 `pyproject.toml` 加入 `extra-paths = ["scripts"]` 修正。 | 已修正 |
| 初始化尺度 | `src/torchnetaug/netaug.py:250-265` | `_widen()` 以最大寬度 `in_max` 初始化動態層，再將原權重複製到前段。新增通道權重標準差比 base 通道小約 `sqrt(max_mult)` 倍，造成 TinyResNet 排序很少把新通道移入 base 模型。 | 設計邊界（可用 `--init max` 覆寫） |
| 單階段取樣 | `src/torchnetaug/netaug.py:181-188, 391-409` | 所有可增強群組共用同一份 `width_mults`。後續已補上 `netaug_step(..., sample_scope="inner")` 與 `inner_only_graph()` 固定外層群組。 | 已由輔助函式支援 |
| DDP 同步 | `src/torchnetaug/train.py:132`、`src/torchnetaug/netaug.py:809-822` | `netaug_step` 會解開 `.module`，但取樣同步仰賴外部傳入同 seed 的 `random.Random`，`sort_channels` 也不會跨行程廣播排列，且未在多卡實測。 | 待核驗限制 |
| 支援層與追蹤 | `src/torchnetaug/graph.py:438-473` | 僅加寬 `nn.Conv2d`（dense 與 depthwise）、2D 輸入的 `nn.Linear` 與 BatchNorm。其餘層與動態控制流保守固定寬度。 | 設計邊界 |

### 每步算力瓶頸實測

在本機 CUDA GPU 上以 MobileNetV2 寬度 0.35（batch 128、32×32 輸入）實測 20 步平均耗時：

- `baseline` 為 10.12 ms / step。
- `netaug_step` 為 43.64 ms / step（4.31 倍）。
- 純寬度切換（`set_base`、`set_random`、`set_base`）為 2.56 ms / step，僅占 5.9%。

結論：NetAug 比 baseline 慢 2.6 至 4.3 倍的瓶頸在於寬網路 GPU 前反向計算量，不是 Python 包裝開銷。論文報告的 +16.7% 來自 16 GPU ImageNet 環境，當時資料載入與通訊占比較高，且官方寬度上限為 2.6 倍。

## 2. 與官方實作的關鍵差異

20 項逐行對照見 [official_diff.md](../reference/official_diff.md)。最影響訓練行為的四項差異如下：

1. **兩階段增強排程。** 官方在後半段（`stop_aug_w_epoch: 75`）固定外層寬度為最小，只繼續抽樣 inverted block 的 expand 通道，並停止排序。本專案早期實驗預設全程對所有群組抽樣寬度。
2. **分開的寬度與 expand 清單。** 官方為外層寬度與 expand 通道分開設定倍數清單（如 `tinymbv2.sh` 的 `[1.0, 1.8, 2.6]` 與 `[1.0, 1.6, 2.2, 2.8]`）。本套件預設所有群組共用同一組 `width_mults`。
3. **最大寬度網路整體初始化。** 官方直接對最大寬度網路套用 `kaiming_uniform`。本套件預設保留原模型權重於前段，需傳入 `--init max` 才整體重初始化。
4. **BN running 統計值策略。** 官方在增強前向更新 running 統計值，並在每個 epoch 驗證前重新校正。本套件預設在增強前向停更 running 統計值（`update_bn_in_aug=False`），減少對 base 統計值的影響。

## 3. 改善方向與 KL 原位蒸餾評估

### 額外監督訊號是否應改用 KL 散度

NetAug 原論文（[arXiv:2110.08890](https://arxiv.org/abs/2110.08890)）使用雙硬標籤聯合損失 `L(base, y) + alpha * L(aug, y)`，不含 KL 散度。用最大寬度網路的軟輸出透過 KL 散度訓練 base 模型與增強網路，屬於 Universally Slimmable Networks（[arXiv:1903.05134](https://arxiv.org/abs/1903.05134)）與 BigNAS（[arXiv:2003.11142](https://arxiv.org/abs/2003.11142)）提出的原位蒸餾。

在 MobileNetV2 寬度 0.35（CUDA）上探測初始權重梯度：

| 額外梯度來源 | 與 base 梯度的餘弦相似度 | 與 base 梯度的長度比 | 行為判讀 |
|---|---|---|---|
| 隨機增強網路硬標籤損失（現行 NetAug） | 0.055 | 1.36 | 初期以高振幅朝近乎正交方向拉扯 base 權重，易造成 MobileNetV2 不穩定 |
| 最大寬度網路 KL 散度（原位蒸餾） | −0.029 | 0.06 | 初期最大寬度網路輸出接近均勻分布，KL 梯度極小，不破壞初期訓練 |

原位蒸餾不能單獨取代隨機取樣，必須搭配三明治取樣。原因有三點：

- 逐群組隨機取樣下，匯出的 ×3 寬模型比單獨訓練低 7.0 至 20.5 個百分點（見 [experiments.md 第 4.3 節](experiments.md#43-匯出的寬模型)）。
- 寬網路訓練不足時，軟輸出缺乏有效類別機率資訊，KL 散度只會傳遞雜訊。
- 三明治取樣每步同時訓練最大寬度網路、base 模型與隨機增強網路，讓最大寬度網路收斂成可靠教師，但每步算力增至 3 次以上前反向傳播。

### 四條改善路線比較

| 路線 | 核心改動 | 解決的問題 | 算力代價 | 主要風險 |
|---|---|---|---|---|
| 1. 對齊官方兩階段配方 | 分離 `inner` 與外層寬度排程、後半段停止外層寬度增強、加入 label smoothing 與 150 epoch 長訓 | 驗證負面結果是否源於短訓與單階段配方 | 中（後半段較快） | 在 32×32 CIFAR 與小型 ResNet 上仍可能無增益 |
| 2. 原位蒸餾加三明治取樣 | 最大寬度網路用硬標籤，base 模型與隨機增強網路用最大寬度網路的 KL 軟目標（`stop_gradient`） | 緩解 MobileNetV2 初期梯度衝突，提供軟目標監督 | 高（每步至少 3 次前反向） | 偏離純 NetAug 定義，訓練耗時大幅增加 |
| 3. NetAug 加外部教師蒸餾 | 保留硬標籤 NetAug，另加已收斂外部大模型的溫度縮放 KL 散度 | 論文 Table 2 顯示兩者互補可疊加 | 高（需額外外部教師前向推論） | 需先訓練外部教師，且可能影響下游遷移任務 |
| 4. 修正架構步幅與資料規模 | 調整 MobileNetV2 初始步幅以符合 32×32 輸入，或改測 ImageNet | 排除總步幅 32 壓成 1×1 特徵圖的失配 | 依資料集規模而定 | 單張 8 GB GPU 難以負擔完整 ImageNet 150 epoch |

## 4. 收尾結果

1. 專案已實作 `inplace_distill_step()`、`sort_channels_by_bn_gamma()` 與總步幅 8 的 MobileNetV2，並依 [experiment_plan.md](experiment_plan.md) 在 Colab L4 完成 seed 0 全部 8 個實驗組。
2. 完整數據與圖表見 [experiments.md 第 5 節](experiments.md#5-步幅-8-mobilenetv2-聚焦實驗seed-0colab-l4)。`distill` 耗時 29.14 分鐘達到 71.02%，高於 40 epoch `baseline`（70.41%），但 110 epoch 等時 baseline `baseline_long` 只花 18.80 分鐘就達到 71.87%。研究至此收尾，不進行第 2 階段，結論維持 [README.md](../../README.md) 不變。
