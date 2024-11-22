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

# pylint: disable=abstract-method
class TypeSpecificAttentionAggregator(MessagePassing): # Input: N x D, Output: N x D
    """_summary_

    Args:
        nn (_type_): _description_
    """
    # pylint: disable=too-many-arguments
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

        self.out_channels = out_channels

        self.heads = heads
        self.negative_slop = negative_slop
        self.dropout = dropout

        self.linear_src = nn.ParameterDict()
        self.linear_dst = nn.ParameterDict()

        dim = self.out_channels // self.heads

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
    # pylint: disable=arguments-differ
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
            alpha_i (Tensor): _description_
            alpha_j (Tensor): _description_
            index (Tensor): _description_
            ptr (Optional[Tensor]): _description_
            size_i (Optional[int]): _description_

        Returns:
            Tensor: _description_
        """
        alpha = alpha_j + alpha_i
        alpha = F.leaky_relu(alpha, self.negative_slop)
        alpha = softmax(
            src=x_j, 
            index=index, 
            ptr=ptr,
            num_nodes=size_i
        )
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        out = x_j * alpha.view(-1, self.heads, 1)
        return out.view(-1, self.out_channels)

    # pylint: disable=missing-docstring
    def __repr__(self):
        pass

class TypeAwareAttentionAggregator(nn.Module): # Input: N x D, Output: N x D
    """_summary_

    Args:
        nn (_type_): _description_
    """

    def __init__(
        self,
        out_channels: int
    ) -> None:
        """_summary_

        Args:
            out_channels (int): _description_
        """
        super().__init__()

        self.k = nn.Linear(out_channels, out_channels)
        self.q = torch.nn.Parameter(torch.empty(1, out_channels))

        self.reset_parameters()

    # pylint: disable=missing-docstring
    def reset_parameters(self):
        pass

    # pylint: disable=missing-docstring
    # pylint: disable=unused-argument
    def forward(
        self,
        embeddings: Tensor,
        with_type_aware_attn: bool = False
    ):
        """_summary_

        Args:
            embeddings (Tensor): _description_
            with_type_aware_attn (bool, optional): _description_. Defaults to False.

        Returns:
            _type_: _description_
        """
        out, attn = self.__aggregate(embeddings, self.q, self.k)

        return out, attn if with_type_aware_attn else out

    # pylint: disable=missing-docstring
    # pylint: disable=unused-argument
    def __aggregate(
        self, 
        inputs: Tensor,
        q: Tensor,
        k: Tensor
    ):
        """_summary_

        Args:
            inputs (Tensor): _description_
            q (Tensor): _description_
            k (Tensor): _description_

        Returns:
            _type_: _description_
        """
        return None, None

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

# pylint: disable=too-many-instance-attributes
class TAHANConv(nn.Module):
    """_summary_
    """

    # pylint: disable=too-many-arguments
    def __init__(
        self,
        in_channels: Dict[str, int],
        out_channels: int,
        metadata: Dict[List[str], List[Tuple[str, str, str]]],
        heads = 1,
        negative_slop = 0.2,
        dropout = 0.6,
        **kwargs
    ) -> None:
        super().__init__(kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.metadata = metadata

        self.type_proj = nn.ModuleDict()
        for node_type, in_channels in self.in_channels.items():
            self.type_proj[node_type] = nn.Linear(
                in_features=in_channels,
                out_features=self.out_channels
            )

        self.type_specific_attn_aggr = TypeSpecificAttentionAggregator(
            out_channels=self.out_channels,
            metadata=self.metadata,
            heads=heads,
            negative_slop=negative_slop,
            dropout=dropout
        )

        self.type_aware_attn_aggr = TypeAwareAttentionAggregator(
            out_channels=self.out_channels
        )

        self.reset_parameters()

    def reset_parameters(self):
        """_summary_
        """

    # pylint: disable=unused-argument
    # pylint: disable=too-many-locals
    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
        target_node_type: str = None,
        with_type_aware_attn: bool = False
    ):
        """_summary_

        Args:
            x_dict (Dict[str, Tensor]): _description_
            edge_index_dict (Dict[Tuple[str, str, str], Tensor]): _description_
            target_node_type (str, optional): _description_. Defaults to None.
            with_type_aware_attn (bool, optional): _description_. Defaults to False.

        Returns:
            _type_: _description_
        """
        # 1- perform type transformation for each node type
        # h_i' = W_Tj * h_i
        x_node_dict, out_dict= {}, {}
        heads, dim = self.heads, self.out_channels // self.heads

        out_dict[target_node_type] = []

        # type projection
        for node_type, x in x_dict.items():
            x_node_dict[node_type] = self.type_proj[node_type](x).view(-1, heads, dim)

        # 2- perform type-specific aggregation by learning pairwise attetnion
        # between target node and each node from its neighborhood for each type.
        for edge_type, edge_index in edge_index_dict.items():
            out = self.type_specific_attn_aggr(
                x_dict=x_node_dict,
                edge_type=edge_type,
                edge_index=edge_index
            )

            out_dict[target_node_type].append(out)

        # h_i^{T1} = a1 * h_i1' + a2 * h_i2' + a3 * h_i3' + a4 * h_i4'
        # h_i^{T2} = a5 * h_i5' + a6 * h_i6'
        # h_i^{T3} = a7 * h_i7' + a8 * h_i8' + a9 * h_i9'
        # 3- perform type-aware aggregation
        if with_type_aware_attn:
            final_embeddings, attn = self.type_aware_attn_aggr(
                embeddings=out_dict[target_node_type],
                with_type_aware_attn=True
            )
            return final_embeddings, attn

        final_embeddings = self.type_aware_attn_aggr(embeddings=out_dict[target_node_type])

        return final_embeddings

    def __repr__(self) -> str:
        pass
