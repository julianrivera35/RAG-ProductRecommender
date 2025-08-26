from abc import ABC,abstractmethod
from typing import List, Optional, Protocol, Tuple
import numpy as np
from pathlib import Path

from rag_recommender.domain import Product, SearchResult

class EmbeddingService(Protocol):
    """
    Interface for embedding generation services
    """
    def encode(self, texts: List[str], **kwargs) -> np.ndarray:
        """
        Generate embeddings for a list of text strings
        """
        ...

class VectorStore(Protocol):
    """
    Interface for vector storage and retrieval
    """
    def add_embeddings(self, embeddings: np.ndarray) -> None:
        """ Add embeddings to the store"""
        ...
    
    def search(self, query_embedding: np.ndarray, top_k:int) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors"""
        ...
    
    def save(self, path: Path) -> None:
        """Save the vector store to a file"""
        ...
    
    def load(self, path: Path) -> None:
        """Load the vector store from a file"""
        ...

class ProductRepository(Protocol):
    """Interface for caching operations"""

    def get_all_products(self) -> List[Product]:
        """Return all products"""
        ...
    
    def get_product_by_id(self, product_id: int) -> Optional[Product]:
        """Find a product by its ID"""
        ...

class CacheService(Protocol):
    """Interface for caching operations"""
    
    def save(self, key: str, data: any, path: Path) -> None:
        """Save data to cache"""
        ...
    
    def load(self, key: str, path: Path) -> Optional[any]:
        """Load data from cache"""
        ...
    
    def exists(self, key: str, path: Path) -> bool:
        """Check if cache exists"""
        ...


class RecommendationFormatter(Protocol):
    """Interface for formatting recommendations"""
    
    def format_recommendations(self, results: List[SearchResult], query: str) -> str:
        """Format search results into readable recommendations"""
        ...