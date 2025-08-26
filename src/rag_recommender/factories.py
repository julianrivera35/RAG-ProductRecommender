from pathlib import Path
from rag_recommender.services import (
    SentenceTransformerService, 
    FAISSVectorStore, 
    InMemoryProductRepository, 
    PickleCacheService, 
    ProductRecommendationService
)
from rag_recommender.formatters import StandardRecommendationFormatter
from rag_recommender.domain import ModelSize


class RecommendationServiceFactory:
    """Factory for creating configured recommendation service"""
    
    @staticmethod
    def create_default_service() -> ProductRecommendationService:
        """Create service with default dependencies"""
        return ProductRecommendationService(
            embedding_service=SentenceTransformerService(ModelSize.MINI),
            vector_store=FAISSVectorStore(),
            product_repository=InMemoryProductRepository(),
            cache_service=PickleCacheService(),
            formatter=StandardRecommendationFormatter(),
            cache_path=Path("cache")
        )
    
    @staticmethod
    def create_high_quality_service() -> ProductRecommendationService:
        """Create service with high-quality embedding model"""
        return ProductRecommendationService(
            embedding_service=SentenceTransformerService(ModelSize.BASE),
            vector_store=FAISSVectorStore(),
            product_repository=InMemoryProductRepository(),
            cache_service=PickleCacheService(),
            formatter=StandardRecommendationFormatter(),
            cache_path=Path("cache")
        )
    
    @staticmethod
    def create_service(model_size: ModelSize = ModelSize.MINI, cache_path: Path = Path("cache")) -> ProductRecommendationService:
        """Create service with custom configuration"""
        return ProductRecommendationService(
            embedding_service=SentenceTransformerService(model_size),
            vector_store=FAISSVectorStore(),
            product_repository=InMemoryProductRepository(),
            cache_service=PickleCacheService(),
            formatter=StandardRecommendationFormatter(),
            cache_path=cache_path
        )