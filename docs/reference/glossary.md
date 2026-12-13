# 術語對照 / Glossary

- 中文與英文文件使用同一組術語。 / Chinese and English documents use the same terms.
- 程式識別字（如 `NetAugModel`）不翻譯。 / Code identifiers (such as `NetAugModel`) are never translated.
- 每個概念只用一個名稱；「避免」欄列出不要再用的同義詞。 / Each concept has one name; the "Avoid" column lists synonyms not to use.

## 模型 / Models

| 中文 | English | 定義 / Definition | 避免 / Avoid |
|---|---|---|---|
| 網路增強 | Network Augmentation (NetAug) | 訓練時把 base 模型放進共用權重的較大網路一起訓練 / train the base model inside larger networks that share its weights | |
| base 模型 | base model | 使用者提供、最後要部署的原始模型 / the user's original model, which is deployed | 小模型、tiny 模型 / tiny model |
| 增強網路 | augmented network | 包含 base 模型、每步隨機抽樣的較寬或較深網路 / a wider or deeper network that contains the base model, sampled each step | 增強模型 |
| 最大寬度網路 | max-width network | 每個可增強群組都取最大寬度的網路 / the network with every free group at its maximum width | 最大寬度模型、動態網路 |
| 動態模型 | dynamic model | 以最大寬度存權重、可切換到任何寬度與深度的模型 / the model that stores weights at maximum width and can switch to any width and depth | 動態網路 |
| 動態層 | dynamic layer | 以最大寬度存權重、執行時切片的層 / a layer stored at maximum width and sliced at run time | |
| 普通層 | plain layer | `torch.nn` 的一般層 / an ordinary `torch.nn` layer | |

## 訓練 / Training

| 中文 | English | 定義 / Definition | 避免 / Avoid |
|---|---|---|---|
| base loss | base loss | base 模型的 loss / the loss of the base model | |
| 增強 loss | augmented loss | 增強網路的 loss，乘上 α 後加到 base loss / the loss of the augmented network, scaled by α and added to the base loss | aug loss |
| 寬度增強 | width augmentation | 加寬通道群組 / widen channel groups | |
| 深度增強 | depth augmentation | 在指定 block 後加入額外 block / add extra blocks after chosen blocks | |
| 寬度倍數 | width multiplier | 群組寬度相對 base 寬度的倍數 / a group's width relative to its base width | |
| 深度增強點 | depth point | 之後可加入額外 block 的 block / a block that may be followed by extra blocks | |
| 額外 block | extra block | 深度增強加入的 block 副本 / a copy of a block added by depth augmentation | |
| 彈性深度 | elastic depth | Once-for-All 的深度取樣方法 / the depth-sampling technique of Once-for-All | |
| 欠擬合 | underfitting | 模型連訓練資料都學不好 / the model cannot fit even the training data | |
| 過擬合 | overfitting | 模型記住訓練資料，但泛化差 / the model fits the training data but generalizes poorly | |
| 配方 | recipe | 訓練超參數與排程的組合 / a set of training hyperparameters and schedules | |
| 原位蒸餾 | inplace distillation | 最大寬度網路用標籤訓練，其軟輸出以 KL 散度指導 base 模型與隨機增強網路 / train the max-width network on labels and distill its soft outputs via KL divergence to the base model and random augmented networks | In-place distillation |
| 三明治取樣 | Sandwich sampling | 每步同時訓練最大寬度網路、base 模型與隨機增強網路的取樣方式 / sample the max-width network, the base model, and random augmented networks at each step | 三明治取樣規則 / Sandwich Rule |
| 加寬範圍 | widen scope | 選擇要加寬的群組範圍（全部可增強群組或只含 inner 群組） / the group scope widened during training (all free groups or inner groups only) | |

## 通道結構 / Channel structure

| 中文 | English | 定義 / Definition | 避免 / Avoid |
|---|---|---|---|
| 通道群組 | channel group | 寬度與順序必須相同的一組通道 / channels that must share width and order | |
| 固定群組 | fixed group | 保持原寬度、不排序的群組 / a group that keeps its original width and is not sorted | |
| 可增強群組 | free group | 可以加寬與排序的群組 / a group that can be widened and sorted | |
| 段 | segment | concat 後，一個群組在通道維度上占的一段 / the slice of the channel dimension that one group occupies after concat | |
| 白名單 | whitelist | 已知逐通道獨立運算的操作 / operations known to act on each channel independently | |
| 生產者 | producer | 輸出某群組的 dense 層 / the dense layer whose output is a group | 產生者 |
| 讀取者 | reader | 讀取某群組的層 / a layer that reads a group | |
| dense 層 | dense layer | `groups=1` 的 conv 或 linear；排列在這裡停下 / a conv with `groups=1` or a linear layer; a permutation stops here | |
| member 層 | member layer | 輸入與輸出是同一群組的層，如 BN、depthwise conv / a layer whose input and output are the same group, such as BN or depthwise conv | 成員層 |
| block | block | 由 `group_kinds()` 從模組階層判定、或由 `blocks=` 指定的模組 / a module found by `group_kinds()` from the module hierarchy, or given with `blocks=` | 區塊、模塊 |
| 追蹤 | tracing | 用 `torch.fx` 記錄模型的運算圖 / record the model's operation graph with `torch.fx` | |

## 排序、BN 與匯出 / Sorting, BN and export

| 中文 | English | 定義 / Definition | 避免 / Avoid |
|---|---|---|---|
| 通道排序 | channel sorting | 把重要的通道移到群組前段 / move important channels to the front of each group | |
| 重要度 | importance | 排序通道的分數；預設為 dense 讀取者權重的 L1 範數（無讀取者時用 dense 生產者），也可用 BN γ 絕對值 / score used to sort channels; defaults to the L1 norm of dense readers' weights (or dense producers when there is no reader), or absolute BN γ | |
| 有序 | ordered | 每個寬度的前 `k` 個通道都是重要度最高的 `k` 個 / for every width, the first `k` channels are the `k` most important ones | 已排好、排序完成 |
| 群組類別 | group kind | `group_kinds()` 的分類：`fixed`、`depth-tied`、`inner`、`concat-segment`、`residual`、`closed` / the classes of `group_kinds()` | 群組種類、群組型別 |
| 排序範圍 | sort scope | `sort_channels(scope=...)` 選擇要排序的群組 / the groups that `sort_channels(scope=...)` sorts | 排序區域 |
| inner 群組 | inner group | 所有層都在同一個 block 內的群組 / a group whose layers are all inside one block | 內部群組 |
| closed 群組 | closed group | 只有一個生產者、不跨 concat 段的群組 / a group with one producer that is not a concat segment | 封閉群組 |
| 排列 | permutation | 通道的新順序 / a new order of the channels | |
| 權重共用 | weight sharing | 所有寬度使用同一組權重 / all widths use the same weights | |
| 綁定權重 | tied weights | 兩個層共用同一個參數張量 / two layers share one parameter tensor | |
| 殘差連接 | residual connection | `x + f(x)` | |
| 恆等函數 | identity function | 輸出等於輸入的函數 / a function whose output equals its input | |
| running 統計值 | running statistics | BN 在訓練中累積的平均與變異數 / the mean and variance that BN accumulates during training | |
| 重新校正 BN 統計值 | BN recalibration | 在指定寬度下重新估計 running 統計值 / re-estimate running statistics at a given width | |
| 匯出 | export | 產生不依賴本套件的普通 PyTorch 模型 / produce a plain PyTorch model that does not need this package | |

## 實驗 / Experiments

| 中文 | English | 定義 / Definition | 避免 / Avoid |
|---|---|---|---|
| 測試準確率 | test accuracy | 測試集的 top-1 準確率 / top-1 accuracy on the test set | |
| 訓練準確率 | train accuracy | 前 10,000 張訓練影像的 top-1 準確率，無資料增強 / top-1 accuracy on the first 10,000 training images, no data augmentation | |
| 配對差異 | paired difference | 同一 seed 的兩個方法相減 / difference between two methods with the same seed | |
| 官方實作 | official implementation | 論文作者（MIT HAN Lab）公開的程式 / the code released by the paper's authors (MIT HAN Lab) | |
| 聚焦實驗 | focused suite | 在步幅 8 MobileNetV2 上比較 8 個實驗組的 CIFAR-100 收尾實驗 / the CIFAR-100 closeout experiment comparing 8 arms on stride-8 MobileNetV2 | 聚焦套件 |
| 實驗組 | arm | 聚焦實驗中的單一訓練組態，如 baseline 或 distill / one training configuration in the focused suite, such as baseline or distill | |
| 等時 baseline | equal-time baseline | 與 NetAug 花費約略相同 GPU 時間的較長 baseline 訓練，對應 baseline_long / a longer baseline run that uses roughly the same GPU time as NetAug, matching baseline_long | 長 baseline、同時間 baseline、同時間對照 |
