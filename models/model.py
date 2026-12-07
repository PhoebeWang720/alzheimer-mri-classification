from __future__ import print_function, division
import os
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import torchvision.models as models
import torch
import torch.nn as nn
from torchvision.models.video import r3d_18, R3D_18_Weights

class ResNet18_3D(nn.Module):
    def __init__(self, fil_num, drop_rate):
        super(ResNet18_3D, self).__init__()
        
        # 載入官方預訓練的 R3D_18 (18層 3D ResNet)
        # weights=R3D_18_Weights.DEFAULT 會下載 ImageNet/Kinetics 預訓練權重
        self.model = r3d_18(weights=R3D_18_Weights.DEFAULT)
        
        # 1. 修改輸入層 (Stem): 原始為 3 channel (RGB)，改為 input_channels (如: 1)
        # r3d_18 的結構中，第一層在 model.stem[0]
        self.model.stem[0] = nn.Conv3d(
            1, 64, 
            kernel_size=(3, 7, 7), 
            stride=(1, 2, 2), 
            padding=(1, 3, 3), 
            bias=False
        )
        
        # 2. 修改分類層 (Heads): 將最後的 fc 改為輸出 num_classes (如: 2)
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(num_ftrs, 2)
        )
    
    def forward(self, x, return_features=False, target_layer_name='layer4'):
        # 1. 進入 Stem (包含你修改過的 Conv3d)
        x = self.model.stem(x)
        
        # 2. 逐層提取特徵，並存入字典
        l1 = self.model.layer1(x)
        l2 = self.model.layer2(l1)
        l3 = self.model.layer3(l2)
        l4 = self.model.layer4(l3)

        # 🔑 建立對照表，對應你想要查看的 "Decoder" 層級
        feature_map_dict = {
            'layer2': l2, 
            'layer3': l3, 
            'layer4': l4
        }
        
        # 取得目標特徵圖
        target_features = feature_map_dict.get(target_layer_name, l4)
        
        # 3. 分類頭 (使用最後一層 l4 進行預測)
        x = self.model.avgpool(l4)
        x = torch.flatten(x, 1)
        logits = self.model.fc(x)
        
        if return_features:
            # 回傳預測結果與指定的特徵圖
            return logits, target_features
        
        return logits
    
