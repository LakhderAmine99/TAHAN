"""
    Base module for data transformers.

    creation date: 11-5-2024.
    by: @LakhderAmine
"""
# pylint: disable=unused-import
from abc import ABC, abstractmethod

# pylint: disable=too-few-public-methods
class BaseTransform(ABC):
    """_summary_

    Args:
        ABC (_type_): _description_
    """
    def __init__(self) -> None:
        pass

    @abstractmethod
    def transform(self):
        """_summary_
        """
        return
