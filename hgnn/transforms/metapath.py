from typing import List, Tuple, Dict
import torch
from torch_geometric.data import HeteroData

MetaPath = List[Dict[str, List[Tuple[str, str]]]]

class MetaPathTransform:
    """_summary_
    """
    def __init__(
        self,
        metapaths: MetaPath,
        max_sampled_neighbors: int,
        drop_original_edge_types: bool = False,
        with_direct_neighbors: bool = True
    ) -> None:

        self.metapaths = metapaths
        self.max_sampled_neighbors = max_sampled_neighbors
        
        self.drop_original_edge_types = drop_original_edge_types
        self.with_direct_neighbors = with_direct_neighbors

    def transform(
        self,
        data: HeteroData
    ) -> HeteroData:
        """_summary_
        """

        edge_index_dict = {}

        for i, metapath in enumerate(self.metapaths):

            edge_type = metapath[0]
            edge_index = self.__edge_index(edge_type, data)

            if self.with_direct_neighbors:

                new_edge_type = (edge_type[0], f'metapath_{i}_direct', edge_type[-1])
                edge_index_dict[new_edge_type] = edge_index

            for _, edge_type2 in enumerate(metapath[1:]):

                edge_index2 = self.__edge_index(edge_type2, data)

                edge_index = torch.matmul(edge_index, edge_index2)

                new_edge_type = (edge_type[0], f'metapath_{i}', edge_type2[-1])
                edge_index_dict[new_edge_type] = edge_index

        return data

    def __sample(
        self, 
        edge_index: torch.Tensor, 
        max_sampled_neighbors: int,
        allow_duplications: bool
    ):
        """_summary_
        """
        return edge_index, max_sampled_neighbors

    def __merge(self):
        """_summary_
        """
        return

    def __edge_index(self, edge_type: Tuple[str, str, str], data: HeteroData):
        """_summary_
        """
        return data[edge_type].edge_index
