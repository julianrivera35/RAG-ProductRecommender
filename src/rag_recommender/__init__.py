from rag_recommender.domain import Product, SearchResult, RecommendationRequest, ModelSize
from rag_recommender.services import ProductRecommendationService
from rag_recommender.factories import RecommendationServiceFactory

__version__ = "1.0.0"
__author__ = "Your Name"

__all__ = [
    "Product",
    "SearchResult", 
    "RecommendationRequest",
    "ModelSize",
    "ProductRecommendationService",
    "RecommendationServiceFactory"
]