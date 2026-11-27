# Modified for this evaluation package: retain the single active attention implementation.
import torch
import torch.nn as nn

class InstanceAttentionModule(nn.Module):
    def __init__(self, input_channels, feature_channels, h = 32, w = 32):
        super(InstanceAttentionModule, self).__init__()
        
        self.input_channels = input_channels
        self.feature_channels = feature_channels
        self.h, self.w = h, w
        hw = h * w

        self.embeddings_conv = nn.Conv2d(input_channels, feature_channels, kernel_size=1)
        self.attention_conv = nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0)
        self.instance_threshold_conv = nn.Conv2d(input_channels, 1, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

        y_coords, x_coords = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        coords = torch.stack([y_coords, x_coords], dim=-1).view(-1, 2).float()
        distance_matrix = torch.cdist(coords, coords, p=1) / max(h, w) 
        self.register_buffer("distance_mask", -distance_matrix)


    def forward(self, feature_map, layer):
        feature_map = feature_map.permute(0, 3, 1, 2)
        b, c, h, w = feature_map.shape
        hw = h * w

        instance_embeddings = self.embeddings_conv(feature_map)
        instance_embeddings = instance_embeddings.view(b, self.feature_channels, hw).permute(0, 2, 1)

        distances = torch.cdist(instance_embeddings, instance_embeddings, p=2)
        sim_scores = torch.exp(-distances ** 2)

        sim_scores = sim_scores + self.distance_mask
        sim_scores = torch.softmax(sim_scores, dim=-1)

        shortcut = self.attention_conv(feature_map)
        Tinst = self.instance_threshold_conv(shortcut)
        Tinst = Tinst.view(b, -1)

        A_inst = sim_scores - Tinst[:, None, :]
        A_inst = torch.max(A_inst, A_inst.new_zeros(A_inst.shape))
        A_inst = self.softmax(A_inst)

        shortcut = shortcut.view(b, self.input_channels, hw)
        instance_attention = torch.bmm(shortcut, A_inst.permute(0, 2, 1))
        instance_attention = instance_attention.view(b, c, h, w)

        res = feature_map + instance_attention
        res = res.permute(0, 2, 3, 1)
        return res
