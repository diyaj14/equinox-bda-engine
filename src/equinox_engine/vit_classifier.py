import torch
import torch.nn as nn
import cv2
import numpy as np
import timm
from PIL import Image
from torchvision import transforms


class SatelliteDeepfakeViT(nn.Module):
    """
    Local Inference Module for the ViT Deepfake Detector.
    Handles both classification and Attention Rollout (Localization).
    Architecture matches SatelliteDeepfakeDetector from KAGGLE_TRAIN_SCRIPT.py.
    """
    def __init__(self, model_path=None, device='cpu'):
        super().__init__()
        self.device = device

        # ViT backbone
        self.model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0)
        embed_dim = self.model.num_features  # 768

        # Dual-branch head — must include Dropout to match training
        self.freq_branch = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 64)
        )
        self.spatial_branch = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 64)
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 2)
        )

        if model_path:
            self._load_weights(model_path, device)

        self.to(device)
        self.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_weights(self, model_path, device):
        """Remap 'backbone.*' → 'model.*' and load with partial matching."""
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        remapped = {}
        for k, v in state_dict.items():
            if k.startswith('backbone.'):
                remapped['model.' + k[len('backbone.'):]] = v
            else:
                remapped[k] = v
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        print(f"[ViT] ✅ Loaded {model_path} | missing={len(missing)} unexpected={len(unexpected)}")

    def forward(self, x):
        features = self.model(x)
        f_out = self.freq_branch(features)
        s_out = self.spatial_branch(features)
        fused = torch.cat([f_out, s_out], dim=1)
        return self.classifier(fused)

    def predict(self, image_path):
        """Returns (prediction: 0=authentic / 1=fake, fake_probability: float)"""
        img = Image.open(image_path).convert('RGB')
        img_t = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.forward(img_t)
            probs = torch.softmax(logits, dim=1)
            score = probs[0][1].item()
            prediction = torch.argmax(logits, dim=1).item()
        return prediction, score

    def generate_attention_map(self, image_path):
        """
        Attention Rollout Radar — highlights which image patches look AI-generated.
        Uses a direct QKV recomputation hook (avoids the zero-tensor bug from attn_drop).
        Returns a (224, 224) float array normalized to [0, 1].
        """
        img = Image.open(image_path).convert('RGB')
        img_t = self.transform(img).unsqueeze(0).to(self.device)

        raw_attn = []

        def get_attn_weights(module, input, output):
            # Recompute post-softmax attention weights from the attn module directly
            B, N, C = input[0].shape
            qkv = module.qkv(input[0]).reshape(
                B, N, 3, module.num_heads, C // module.num_heads
            ).permute(2, 0, 3, 1, 4)
            q, k, _ = qkv.unbind(0)
            scale = (C // module.num_heads) ** -0.5
            attn = (q @ k.transpose(-2, -1)) * scale
            attn = attn.softmax(dim=-1)
            raw_attn.append(attn.detach().cpu())

        hooks = [block.attn.register_forward_hook(get_attn_weights) for block in self.model.blocks]

        with torch.no_grad():
            _ = self.model(img_t)

        for h in hooks:
            h.remove()

        if not raw_attn:
            return np.zeros((224, 224), dtype=np.float32)

        # Attention Rollout: propagate attention across all 12 layers
        result = torch.eye(raw_attn[0].size(-1))
        for attn_w in raw_attn:
            heads_fused = attn_w.mean(dim=1).squeeze(0)  # [N, N]
            I = torch.eye(heads_fused.size(-1))
            a = (heads_fused + I) / 2
            a = a / a.sum(dim=-1, keepdim=True)
            result = torch.matmul(a, result)

        # CLS token (row 0) → spatial patches (cols 1+)
        mask = result[0, 1:].numpy()
        size = int(mask.shape[0] ** 0.5)
        mask = mask.reshape(size, size)
        mask = cv2.resize(mask, (224, 224))
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        return mask
