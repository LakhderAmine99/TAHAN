"""_summary_
"""
# pylint: disable=unused-import
from typing import Union, Dict, Tuple, List, Any, Optional
import torch
import torch.nn.functional as F 
from torch import nn
from torch_geometric.nn.conv import MessagePassing, HANConv, RGATConv, HGTConv, GATConv
from torch_geometric.typing import Tensor, SparseTensor
from torch_geometric.utils import softmax

class TypeSpecificAttentionAggregator(MessagePassing):
    """_summary_

    Args:
        nn (_type_): _description_
    """
    def __init__(
        self,
        out_channels: int,
        metadata: Tuple[List[str], List[Tuple[str, str, str]]],
        heads: int = 1,
        negative_slop: float = 0.2,
        dropout: float = 0.6
    ) -> None:
        """_summary_

        Args:
            out_channels (int): _description_
            metadata (Tuple[List[str], List[Tuple[str, str, str]]]): _description_
            heads (int, optional): _description_. Defaults to 1.
            negative_slop (float, optional): _description_. Defaults to 0.2.
            dropout (float, optional): _description_. Defaults to 0.6.
        """
        super().__init__(
            aggr='add',
            node_dim=0,
            flow='target_to_source'
        )

        self.heads = heads
        self.negative_slop = negative_slop
        self.dropout = dropout

        self.linear_src = nn.ParameterDict()
        self.linear_dst = nn.ParameterDict()

        dim = out_channels // self.heads

        for edge_type in metadata[1]:
            edge_type = '__'.join(edge_type)
            self.linear_src[edge_type] = nn.Parameter(torch.empty(1, self.heads, dim))   
            self.linear_dst[edge_type] = nn.Parameter(torch.empty(1, self.heads, dim))

        self.out_dict = {}

        self.reset_parameters()  

    # pylint: disable=missing-docstring
    def reset_parameters(self):
        # reset all parameters logic here
        pass

    # pylint: disable=missing-docstring
    # pylint: disable=unused-argument
    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_type: Tuple[str, str, str],
        edge_index: Union[Tensor, SparseTensor]
    ):
        """_summary_

        Args:
            x_dict (Dict[str, Tensor]): _description_
            edge_type (Tuple[str, str, str]): _description_
            edge_index (Union[Tensor, SparseTensor]): _description_

        Returns:
            _type_: _description_
        """
        src_type, _, dst_type = edge_type
        edge_type = '__'.join(edge_type)

        linear_src, linear_dst = self.linear_src[src_type], self.linear_dst[dst_type]

        x_src = x_dict[src_type]
        x_dst = x_dict[dst_type]

        alpha_src = (x_src * linear_src).sum(dim=-1)
        alpha_dst = (x_dst * linear_dst).sum(dim=-1)

        out = self.propagate(
            edge_index=edge_index,
            x=(x_src, x_dst),
            alpha=(alpha_src, alpha_dst)
        )

        return F.relu(out)

    def message(
        self, 
        x_j: Tensor,
        alpha_i: Tensor,
        alpha_j: Tensor,
        index: Tensor,
        ptr: Optional[Tensor],
        size_i: Optional[int]
    ) -> Tensor:
        """_summary_

        Args:
            x_j (Tensor): _description_

        Returns:
            Tensor: _description_
        """
        out = x_j
        return out

    # pylint: disable=missing-docstring
    def __repr__(self):
        pass

class TypeAwareAttentionAggregator(nn.Module):
    """_summary_

    Args:
        nn (_type_): _description_
    """

    def __init__(
        self, 
    ) -> None:
        """_summary_
        """
        super().__init__()

    # pylint: disable=missing-docstring
    def reset_parameters(self):
        pass

    # pylint: disable=missing-docstring
    # pylint: disable=unused-argument
    def forward(self, embeddings: Tensor):
        return

    # pylint: disable=missing-docstring
    # pylint: disable=unused-argument
    def __aggregate(self):
        return

    def __repr__(self):
        pass

class TransformerAggregator(torch.nn.Module):
    """_summary_
    Args:
        torch (_type_): _description_
    """
    def forward(self):
        """_summary_
        """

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
