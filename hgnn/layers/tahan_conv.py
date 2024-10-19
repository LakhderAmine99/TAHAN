from typing import Union
import torch
from torch_geometric.nn.conv import HANConv, RGATConv

class Transformer(torch.nn): ...

# def type_specific_attention_aggregator(): ...

# def type_aware_attention_aggregator(): ...

class TAHANConv():
    def __init__(
        self,
        in_channels: Union[int],
        out_channels: int,
        metadata: any,
        heads: int,
        dropout: float = 0.0
    ) -> None:
        pass
    
    def reset_parameters(self):
        pass
    
    def forward(
        self,
        x_dict: any,
        edge_index_dict: any,
        with_type_specific_attention_weights: bool,
        with_type_aware_attention_weights: bool
    ):
        pass
    
    def message(self):
        pass
    
    def __repr__(self) -> str:
        pass