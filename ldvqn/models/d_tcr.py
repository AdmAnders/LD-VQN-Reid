"""Dynamic Text-Conditioned Routing (D-TCR) block with latent component nodes.

version 1 (VeRi-776, VeRi-Wild recipes):  GELU, output = FFN(LN(T + routed)),
                                           orthogonality on the learned component nodes.
version 2 (VehicleID recipe, VLM_vehicleid training code):
                                           ReLU, output = LN4(T' + FFN(T')) with T' = LN3(T + routed),
                                           orthogonality on the visually grounded (per-sample) nodes.
"""
import torch
import torch.nn as nn


class DynamicTextConditionedRouting(nn.Module):
    def __init__(self, embed_dim, num_heads=8, num_components=16, version=1):
        super().__init__()
        self.num_components, self.num_heads, self.version = num_components, num_heads, version
        act = nn.GELU if version == 1 else nn.ReLU
        self.component_nodes = nn.Parameter(torch.randn(1, num_components, embed_dim))
        nn.init.xavier_uniform_(self.component_nodes)
        self.text_to_graph = nn.Sequential(nn.Linear(embed_dim, embed_dim // 2), act(),
                                           nn.Linear(embed_dim // 2, num_heads * num_components ** 2), nn.Sigmoid())
        self.graph_self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.cross_image_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.cross_text_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(embed_dim), nn.LayerNorm(embed_dim), nn.LayerNorm(embed_dim)
        if version == 2:
            self.norm4 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), act(), nn.Dropout(0.1),
                                 nn.Linear(embed_dim * 2, embed_dim))

    def forward(self, text_embeds, image_embeds):
        b = image_embeds.shape[0]
        nodes = self.component_nodes.expand(b, -1, -1)
        dynamic_adj = self.text_to_graph(text_embeds.mean(dim=1)).view(
            b * self.num_heads, self.num_components, self.num_components)
        n_graph, _ = self.graph_self_attn(nodes, nodes, nodes, attn_mask=dynamic_adj)
        nodes = self.norm1(nodes + n_graph)
        n_img, img_attn = self.cross_image_attn(nodes, image_embeds, image_embeds)
        nodes = self.norm2(nodes + n_img)
        t_routed, _ = self.cross_text_attn(text_embeds, nodes, nodes)
        if self.version == 1:
            return self.ffn(self.norm3(text_embeds + t_routed)), {"img_attn": img_attn, "nodes": self.component_nodes}
        t = self.norm3(text_embeds + t_routed)
        return self.norm4(t + self.ffn(t)), {"img_attn": img_attn, "nodes": nodes}
