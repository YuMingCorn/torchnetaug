# neural_network_augmentation

純 PyTorch 的神經網路增強（NetAug）套件 `torchnetaug`。專案實驗研究已於 2026-12-13 收尾封存：實作符合論文定義，但 NetAug 與原位蒸餾在本專案的 CIFAR 實驗（含 seed 0 的步幅 8 MobileNetV2 聚焦實驗）中都沒有勝過等時 baseline。結論見 [README.md](README.md)，文件在 `docs/`（API 在 `docs/howto/usage.md`，設計在 `docs/explanation/design.md`，全部實驗結果與 `docs/figures/focused_suite.png` 在 `docs/explanation/experiments.md`，聚焦實驗事前協議在 `docs/explanation/experiment_plan.md`）。

## 驗證

- 改完後執行 `uv run pytest`、`uvx ruff check .` 與 `uvx ty check`。程式碼註解、命名、文件中英成對、glossary 用語、清單長度與文件範例都由它們檢查。
- 不要為了符合規範而修改或重新格式化沒有其他改動的舊檔案。
- 英文文件寫成 ASD-STE100 Issue 9 風格。測試只檢查句長與被動語態，其餘靠判斷。
- 中文回應與中文文件也用短句、主動語態，每句一個指示。用語依 `docs/reference/glossary.md`。
- 改中文文件時同步改英文版的內容。測試只比對兩者的結構。
- 文件中的流程用 Mermaid 圖。

## 環境

- Windows 10，RTX 3060 Ti（8 GB）。系統沒有 Python，一律用 `uv run ...`。
- Python 與 PyTorch 用最新版。本機鎖定 cu128 版（`pyproject.toml` 設定 `pytorch-cu128` 來源，目前本機驅動為 621.47）。
- PyPI 最新 torch 的 CPU 版測試指令：`uv run --isolated --no-project --no-sources --with "torch==2.15.0" --with torchvision --with pytest --with-editable . pytest`。
- CIFAR 官方主機的 SSL 憑證過期，Python 下載會失敗。用 `curl -L` 下載到 `data/`，torchvision 會檢查 MD5。
