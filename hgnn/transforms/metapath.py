from typing import List, Tuple, Dict
from torch_geometric.data import HeteroData
# from torch_geometric.transforms import AddMetaPaths

# dblp_metapaths = [
#     [('author', 'paper'), ('paper', 'author')],  # co-authors, direct papers
#     [
#         ('author', 'paper'), ('paper', 'term'),
#         ('term', 'paper'), ('paper', 'author')
#     ],  # n-hop authors, n-hop papers, direct papers, terms
# ]

# imdb_metapaths = [
#     [('movie', 'actor'), ('actor', 'movie')],  # movies, actors
#     [('movie', 'director'), ('director', 'movie')]  # movies, directors
# ]

# acm_metapaths = [
#     [('paper', 'paper')],  # directly connected papers even by ref or cite
#     [('paper', 'author'), ('author', 'paper')],  # papers by same author
#     [('paper', 'subject'), ('subject', 'paper')],  # papers with same subject
#     [('paper', 'term'), ('term', 'paper')]  # papers with same term
# ]

MetaPath = List[Dict[str, List[Tuple[str, str]]]]


class MetaPathTransform:
    """_summary_
    """
    def __init__(
        self,
        metapaths: MetaPath,
        max_sampled_neighbors: int,
        drop_original_edge_types: bool = False
    ) -> None:

        self.metapaths = metapaths
        self.max_sampled_neighbors = max_sampled_neighbors
        
        self.drop_original_edge_types = drop_original_edge_types

    def transform(
        self,
        data: HeteroData
    ) -> HeteroData:
        """_summary_
        """
        return data

    def _sample(self):
        """_summary_
        """
        return

    def _edge_index(self):
        """_summary_
        """
        return
