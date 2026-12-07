# 阿茲海默症 MRI 影像分類（CN vs AD）

以 3D ResNet-18 對腦部結構性 MRI 進行認知正常（CN）與阿茲海默症（AD）的二分類，透過 Kinetics-400 預訓練權重進行遷移學習，並以 Grad-CAM 視覺化模型關注區域，提升可解釋性。

## 專題概述

- **任務**：二分類 — CN vs AD
- **資料**：ADNI（Alzheimer's Disease Neuroimaging Initiative）T1 加權腦部 MRI
- **模型**：3D ResNet-18（以 Kinetics-400 預訓練權重進行遷移學習）
- **可解釋性**：產生 ResNet layer2、layer3、layer4 的 Grad-CAM 熱力圖
- **評估方式**：重複 5 次實驗（exp0–exp4），各自切分訓練集／驗證集／測試集

## 專案結構

```
.
├── main.py                  # 訓練與評估主程式
├── inference_demo.py        # 推論示範
├── configs/
│   └── config.json          # 超參數與路徑設定
├── data/
│   └── dataloader.py        # 資料集與資料載入
├── models/
│   ├── model.py             # 3D ResNet-18 模型
│   └── model_wrapper.py     # 訓練／測試流程
├── Preprocess/
│   ├── registration.sh
│   ├── registration.py                       # 影像配準
│   ├── back_remove.py                        # 背景去除
│   └── intensity_normalization_and_clip.py   # 強度正規化與截斷
├── utils/
│   ├── utils.py
│   └── plot.py              # 繪製準確率／損失曲線與混淆矩陣
└── checkpoint_dir/final/    # exp0–exp4 的訓練紀錄、曲線與混淆矩陣
```

## 前處理流程

1. 影像配準（`Preprocess/registration.sh`、`registration.py`）
2. 背景去除（`Preprocess/back_remove.py`）
3. 強度正規化與截斷（`Preprocess/intensity_normalization_and_clip.py`）

## 參數設定

`configs/config.json` 主要設定：

| 參數 | 數值 |
|---|---|
| repeat_time | 5 |
| batch_size | 2 |
| learning_rate | 0.0001 |
| train_epochs | 100 |
| drop_rate | 0.3 |

執行前，請將 `config.json` 中的 `Data_dir` 與 `checkpoint_dir` 改成自己電腦上的路徑。

## 執行方式

```bash
python main.py
```

## 實驗結果

各次實驗的訓練曲線、混淆矩陣與測試指標，存放於 `checkpoint_dir/final/ResNet18_3D_exp*/`。

## 資料取得

本專案**不提供** MRI 影像資料。ADNI 資料受 ADNI 資料使用協議（Data Use Agreement）規範，不得重新散布。如需重現本研究，請至 [adni.loni.usc.edu](https://adni.loni.usc.edu/) 申請資料使用權限。

## 致謝

本專案使用之資料取自 Alzheimer's Disease Neuroimaging Initiative（ADNI）資料庫（adni.loni.usc.edu）。
