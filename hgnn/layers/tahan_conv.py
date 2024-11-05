"""_summary_
"""
# pylint: disable=unused-import
from typing import Union, Dict, Tuple, List
import torch
import torch.nn.functional as F 
from torch import nn
from torch_geometric.nn.conv import MessagePassing, HANConv, RGATConv
from torch_geometric.typing import Tensor, SparseTensor
from torch_geometric.utils import softmax

class Transformer(torch.nn.Module):
    """_summary_
    Args:
        torch (_type_): _description_
    """
    def forward(self):
        """_summary_
        """

class TypeSpecificAttentionAggregator(nn.Module):
    """_summary_

    Args:
        nn (_type_): _description_
    """

    # pylint: disable=missing-docstring
    def forward(self):
        return

class TypeAwareAttentionAggregator(nn.Module):
    """_summary_

    Args:
        nn (_type_): _description_
    """

    # pylint: disable=missing-docstring
    def forward(self):
        return

# def type_specific_attention_aggregator(): ...

# def type_aware_attention_aggregator(): ...

class TAHANConv(nn.Module):
    """_summary_
    """
    def __init__(
        self,
        in_channels: Dict[str, int],
        out_channels: int,
        metadata: Dict[List[str], List[Tuple[str, str, str]]],
        heads: int = 1,
        dropout: float = 0.6,
        **kwargs
    ) -> None:
        super().__init__(aggr='add', node_dim=0, **kwargs)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.metadata = metadata
        
        self.heads = heads
        self.dropout = dropout
        
        self.type_proj = nn.ModuleDict()
        
        for node_type, in_channels in self.in_channels.items():
            self.type_proj[node_type] = nn.Linear(
                in_features=in_channels,
                out_features=self.out_channels
            )
            
        self.lin_src, self.lin_dst = nn.ParameterDict(), nn.ParameterDict()
        
        for edge_type in metadata[1]:
            edge_type = '__'.join(edge_type)
            self.lin_src[edge_type] = nn.Parameter(torch.empty(1, heads, self.out_channels // heads))
            self.lin_dst[edge_type] = nn.Parameter(torch.empty(1, heads, self.out_channels // heads))
            
        self.reset_parameters()

    def reset_parameters(self):
        """_summary_
        """

    # pylint: disable=unused-argument
    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
        # with_type_specific_attention_weights: bool,
        # with_type_aware_attention_weights: bool
    ):
        """_summary_

        Args:
            x_dict (any): _description_
            edge_index_dict (any): _description_
            with_type_specific_attention_weights (bool): _description_
            with_type_aware_attention_weights (bool): _description_
        """
        # 1- perform type transformation for each node type
        # h_i' = W_Tj * h_i
        x_node_dict, out_dict= {}, {}
        heads, dim = self.heads, self.out_channels // self.heads

        # type projection
        for node_type, x in x_dict.items():
            x_node_dict[node_type] = self.type_proj[node_type](x).view(-1, heads, dim)
            out_dict[node_type] = []

        # 2- perform type-specific aggregation by learning pairwise attetnion
        # between target node and each node from its neighborhood for each type.
        for edge_type, edge_index in edge_index_dict.items():
            src_type, _, dst_type = edge_type
            edge_type = '__'.join(edge_type)

            lin_src = self.lin_src[src_type]
            lin_dst = self.lin_dst[dst_type]

            x_src = x_node_dict[src_type]
            x_dst = x_node_dict[dst_type]

            alpha_src = (x_src * lin_src).sum(dim=-1)
            alpha_dst = (x_dst * lin_dst).sum(dim=-1)

            # now propagate the attention scores based on the edge_index
            out = self.propagate(
                edge_index=edge_index, 
                x=(x_src, x_dst), 
                alpha=(alpha_src, alpha_dst)
            )

            out = F.relu(out)
            out_dict[dst_type].append(out)

        # h_i^{T1} = a1 * h_i1' + a2 * h_i2' + a3 * h_i3' + a4 * h_i4'
        # h_i^{T2} = a5 * h_i5' + a6 * h_i6'
        # h_i^{T3} = a7 * h_i7' + a8 * h_i8' + a9 * h_i9'

        # 3- perform type-aware aggregation
        type_aware_attn_dict = {}
        for node_type, outs in out_dict.items():
            out, attn = self.__aggregate(outs)
            out_dict[node_type] = out
            type_aware_attn_dict[node_type] = attn

        return out_dict

    def message(
        self,
        x_j: Tensor,
        alpha_i: Tensor,
        alpha_j: Tensor,
        index: Tensor,
        ptr: None,
    ):
        """_summary_
        """
        alpha = alpha_i + alpha_j
        alpha = F.leaky_relu(alpha, 0.2)
        alpha = softmax(alpha, index, ptr)
        alpha = F.dropout(alpha, self.dropout, self.training)
        out = x_j * alpha.view(-1, self.heads, 1)
        return out

    def propagate(
        self,
        edge_index: Tensor,
        x: Tuple[Tensor, Tensor],
        alpha: Tuple[Tensor, Tensor]
    ):
        """_summary_
        """
        # add all logic for message passing here
        return []

    def __aggregate(self, x):
        """_summary_

        Returns:
            _type_: _description_
        """
        return None, None

    def __repr__(self) -> str:
        pass

# import torch
# import torch.nn as nn
# from torch import Tensor
# from torch.nn.functional import softmax
# from typing import Dict, Tuple, Union

# class TAHANConv(nn.Module):
#     """Implementation of TAHANConv for type-specific and type-aware aggregation in heterogeneous graphs."""
    
#     def __init__(
#         self,
#         in_channels: Dict[str, int],
#         out_channels: int,
#         metadata: Tuple[Dict[str, int], Tuple[str, str, str]],
#         heads: int = 1,
#         dropout: float = 0.6
#     ) -> None:
#         super().__init__()
        
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.metadata = metadata
#         self.heads = heads
#         self.dropout = dropout
        
#         # Linear layers for node-type transformations
#         self.type_proj = nn.ModuleDict({
#             node_type: nn.Linear(in_features=in_dim, out_features=self.out_channels)
#             for node_type, in_dim in self.in_channels.items()
#         })
        
#         # Parameters for edge-type-specific transformations
#         self.lin_src = nn.ParameterDict()
#         self.lin_dst = nn.ParameterDict()
        
#         for edge_type in metadata[1]:
#             edge_type = '__'.join(edge_type)
#             self.lin_src[edge_type] = nn.Parameter(torch.empty(1, heads, self.out_channels // heads))
#             self.lin_dst[edge_type] = nn.Parameter(torch.empty(1, heads, self.out_channels // heads))
        
#         self.reset_parameters()

#     def reset_parameters(self):
#         """Initialize parameters."""
#         for proj in self.type_proj.values():
#             nn.init.xavier_uniform_(proj.weight)
#         for param in self.lin_src.values():
#             nn.init.xavier_uniform_(param)
#         for param in self.lin_dst.values():
#             nn.init.xavier_uniform_(param)

#     def forward(
#         self,
#         x_dict: Dict[str, Tensor],
#         edge_index_dict: Dict[Tuple[str, str, str], Tensor],
#         with_type_specific_attention_weights: bool = False,
#         with_type_aware_attention_weights: bool = False
#     ) -> Dict[str, Tensor]:
#         """Forward propagation in the TAHANConv layer."""
        
#         # Step 1: Apply node-type transformation
#         x_node_dict = {
#             node_type: self.type_proj[node_type](x) for node_type, x in x_dict.items()
#         }
        
#         # Step 2: Type-specific aggregation for each edge type
#         out_dict = {}
#         for edge_type, edge_index in edge_index_dict.items():
#             src_type, _, dst_type = edge_type
#             edge_type = '__'.join(edge_type)
            
#             lin_src = self.lin_src[edge_type]
#             lin_dst = self.lin_dst[edge_type]
            
#             x_src = x_node_dict[src_type]
#             x_dst = x_node_dict[dst_type]
            
#             alpha_src = (x_src.unsqueeze(1) * lin_src).sum(dim=-1)
#             alpha_dst = (x_dst.unsqueeze(1) * lin_dst).sum(dim=-1)
            
#             # Propagate with attention mechanism
#             out = self.propagate(edge_index, x=(x_src, x_dst), alpha=(alpha_src, alpha_dst))
#             out = nn.ReLU()(out)  # Apply ReLU after aggregation
#             if dst_type in out_dict:
#                 out_dict[dst_type] += out
#             else:
#                 out_dict[dst_type] = out

#         return out_dict

#     def message(
#         self,
#         x_j: Tensor,
#         alpha_i: Tensor,
#         alpha_j: Tensor,
#         index: Tensor,
#         ptr: None = None
#     ) -> Tensor:
#         """Compute message with attention."""
        
#         alpha = alpha_i + alpha_j
#         alpha = nn.LeakyReLU(0.2)(alpha)
#         alpha = softmax(alpha, index, ptr)
#         alpha = nn.Dropout(self.dropout)(alpha)
#         out = x_j * alpha.view(-1, self.heads, 1)
#         return out
    
#     def propagate(
#         self,
#         edge_index: Tensor,
#         x: Tuple[Tensor, Tensor],
#         alpha: Tuple[Tensor, Tensor]
#     ) -> Tensor:
#         """Custom propagate function for message passing."""
        
#         src, dst = edge_index
#         x_src, x_dst = x
#         alpha_src, alpha_dst = alpha

#         messages = self.message(x_src[src], alpha_src[src], alpha_dst[dst], index=dst)
#         out = torch.zeros_like(x_dst).scatter_add_(0, dst.unsqueeze(-1).expand(-1, x_dst.size(1)), messages)
        
#         return out

#     def __repr__(self) -> str:
#         return f"{self.__class__.__name__}(in_channels={self.in_channels}, out_channels={self.out_channels}, heads={self.heads})"
