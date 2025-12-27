import torch
from torch_scatter import scatter_mean
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from fusion import iAFF
import os
import config

class AFF_ResidualUpdateLayer:
	def __init__(self, embed_dim):
		# Residual transform: maps aggregated neighbor embeddings to update vectors
		self.res_transform = torch.nn.Linear(embed_dim, embed_dim).cuda()
		torch.nn.init.normal_(self.res_transform.weight, mean=0, std=0.01)
		torch.nn.init.zeros_(self.res_transform.bias)
		# fusion module
		self.fuse_mode = iAFF(channels=embed_dim).cuda()
	def __call__(self, all_ent, edge_index):
		"""
		Perform two separate residual updates:
		(1) Based on tail-to-head aggregation (original direction)
		(2) Based on head-to-tail aggregation (reverse direction)
		"""

		# ---------- (1) Update based on tails aggregated for each head ----------
		mean_agg_t2h = scatter_mean(all_ent[edge_index[1]], edge_index[0], dim=0)  # Aggregate tail embeddings per head
		head_indices = edge_index[0].unique()
		updated_by_tail = all_ent.clone()
		residual_tail = self.res_transform(mean_agg_t2h[head_indices])
		ori_reshaped = all_ent[head_indices].view(head_indices.size(0), -1, 1, 1)
		residual_reshaped = residual_tail.view(residual_tail.size(0), -1, 1, 1)
		updated_by_tail[head_indices] = self.fuse_mode(ori_reshaped, residual_reshaped).squeeze()

		# ---------- (2) Update based on heads aggregated for each tail ----------
		mean_agg_h2t = scatter_mean(all_ent[edge_index[0]], edge_index[1], dim=0)  # Aggregate head embeddings per tail
		tail_indices = edge_index[1].unique()
		updated_by_head = all_ent.clone()
		residual_head = self.res_transform(mean_agg_h2t[tail_indices])
		ori_reshaped_rev = all_ent[tail_indices].view(tail_indices.size(0), -1, 1, 1)
		residual_reshaped_rev = residual_head.view(residual_head.size(0), -1, 1, 1)
		updated_by_head[tail_indices] = self.fuse_mode(ori_reshaped_rev, residual_reshaped_rev).squeeze()

		# Return two separately updated representations (do not merge)
		return updated_by_tail, updated_by_head

