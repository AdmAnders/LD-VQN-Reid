"""LD-VQN: CLIP ViT-L/14-336 + Multi-Level Adapter + stacked D-TCR blocks + DeBERTa-v3 + GeM/BNNeck head."""
import torch
import torch.nn as nn

from .d_tcr import DynamicTextConditionedRouting
from .mla import MultiLevelAdapter
from .pooling import GeM


class LDVQN(nn.Module):
    """Training mode returns (logits, global_feature, attentions); eval mode returns the BN-neck feature
    (and the D-TCR attentions with ``return_attn=True``, used by tools/visualize_attention.py)."""

    def __init__(self, num_classes, cfg):
        super().__init__()
        from transformers import CLIPVisionModel, DebertaV2Model
        self.vision_encoder = CLIPVisionModel.from_pretrained(cfg["clip_backbone"])
        core = getattr(self.vision_encoder, "vision_model", self.vision_encoder)   # transformers 4.x / 5.x
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        for layer in core.encoder.layers[cfg["vision_trainable_from"]:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in core.post_layernorm.parameters():
            p.requires_grad = True
        self.v_dim = self.vision_encoder.config.hidden_size

        self.deberta = DebertaV2Model.from_pretrained(cfg["text_backbone"])
        if cfg.get("text_trainable_from") is not None:
            for p in self.deberta.parameters():
                p.requires_grad = False
            for layer in self.deberta.encoder.layer[cfg["text_trainable_from"]:]:
                for p in layer.parameters():
                    p.requires_grad = True

        self.proj = nn.Linear(self.deberta.config.hidden_size, self.v_dim)
        self.ml_adapter = MultiLevelAdapter(self.v_dim, cfg["clip_layers"])
        self.fusion_module = nn.ModuleList([
            DynamicTextConditionedRouting(self.v_dim, cfg["num_heads"], cfg["num_components"],
                                          cfg.get("dtcr_version", 1))
            for _ in range(cfg["q_layers"])])
        self.gem = GeM()
        self.bn = nn.BatchNorm1d(self.v_dim)
        self.classifier = nn.Linear(self.v_dim, num_classes, bias=False)

    def forward(self, img, ids, mask, return_attn=False):
        with torch.set_grad_enabled(self.training):
            v_out = self.vision_encoder(pixel_values=img.to(next(self.vision_encoder.parameters()).dtype),
                                        output_hidden_states=True)
        img_f = self.ml_adapter(v_out.hidden_states)
        txt_f = self.proj(self.deberta(input_ids=ids, attention_mask=mask).last_hidden_state)
        attns = []
        for layer in self.fusion_module:
            txt_f, a = layer(txt_f, img_f)
            attns.append(a)
        g_feat = self.gem(txt_f)
        bn_feat = self.bn(g_feat)
        if self.training:
            return self.classifier(bn_feat), g_feat, attns
        return (bn_feat, attns) if return_attn else bn_feat
