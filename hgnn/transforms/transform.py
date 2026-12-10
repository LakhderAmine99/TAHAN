from abc import ABC, abstractmethod

from torch_geometric.data import HeteroData


# pylint: disable=too-few-public-methods
class BaseTransform(ABC):
    def __call__(self, data: HeteroData) -> HeteroData:
        return self.transform(data)

    @abstractmethod
    def transform(self, data: HeteroData) -> HeteroData:
        pass
