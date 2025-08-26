from dataclasses import dataclass,asdict
from typing import List,Dict
from enum import Enum

@dataclass(frozen=True)
class Product:
    """
    Inmutable product entity
    """
    id:int
    name:str
    category:str
    price:float
    description:str
    features:List[str]

    def get_searchable_text(self) -> str:
        """Generate text representation for embedding"""
        features_text = " ".join(self.features)
        return f"{self.name} {self.description} {features_text} {self.category}"

@dataclass(frozen=True)
class SearchResult:
    """
    Search result with product and relevance score
    """
    product: Product
    similarity_score: float

    def to_dict(self) -> Dict:
        """
        Convert to dictionary for serialization
        """
        result = asdict(self.product)
        result["similarity_score"] = self.similarity_score
        return result

@dataclass(frozen=True)
class RecommendationRequest:
    """
    Request parameters for recommendations
    """
    query: str
    top_k: int = 3
    min_similarity: float = 0.0

class ModelSize(Enum):
    """
    Available model sizes for embeddings
    """
    MINI = "all-MiniLM-L6-v2"
    BASE = "all-mpnet-base-v2"
