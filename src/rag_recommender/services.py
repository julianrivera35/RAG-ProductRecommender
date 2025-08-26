import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import logging
import threading
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from rag_recommender.interfaces import EmbeddingService, VectorStore, ProductRepository, CacheService, RecommendationFormatter
from rag_recommender.domain import Product, SearchResult, RecommendationRequest, ModelSize

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentenceTransformerService:
    """Embedding service using SentenceTransformers"""
    
    def __init__(self, model_size: ModelSize = ModelSize.MINI):
        self._model_name = model_size.value
        self._model: Optional[SentenceTransformer] = None
        self._lock = threading.Lock()
    
    @property
    def model(self) -> SentenceTransformer:
        """Lazy loading of model (reduces startup time) - thread safe"""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info(f"Loading embedding model: {self._model_name}")
                    self._model = SentenceTransformer(self._model_name)
        return self._model
    
    def encode(self, texts: List[str], **kwargs) -> np.ndarray:
        """Generate embeddings for input texts"""
        return self.model.encode(texts, **kwargs)


class FAISSVectorStore:
    """FAISS-based vector storage implementation"""
    
    def __init__(self):
        self._index: Optional[faiss.Index] = None
        self._dimension: Optional[int] = None
    
    def add_embeddings(self, embeddings: np.ndarray) -> None:
        """Add embeddings to the vector store"""
        if self._index is None:
            self._dimension = embeddings.shape[1]
            self._index = faiss.IndexFlatIP(self._dimension)
        
        faiss.normalize_L2(embeddings)
        self._index.add(embeddings)
        logger.info(f"Added {len(embeddings)} embeddings to vector store")
    
    def search(self, query_embedding: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors"""
        if self._index is None:
            raise ValueError("Vector store not initialized. Add embeddings first.")
        
        faiss.normalize_L2(query_embedding)
        scores, indices = self._index.search(query_embedding, top_k)
        return scores[0], indices[0]
    
    def save(self, path: Path) -> None:
        """Save index to disk"""
        if self._index is not None:
            faiss.write_index(self._index, str(path))
    
    def load(self, path: Path) -> bool:
        """Load index from disk"""
        if path.exists():
            self._index = faiss.read_index(str(path))
            return True
        return False


class InMemoryProductRepository:
    """In-memory product repository with sample data"""
    
    def __init__(self):
        self._products = self._create_sample_products()
    
    def get_all_products(self) -> List[Product]:
        """Return all products"""
        return self._products
    
    def get_product_by_id(self, product_id: int) -> Optional[Product]:
        """Find product by ID"""
        return next((p for p in self._products if p.id == product_id), None)
    
    def _create_sample_products(self) -> List[Product]:
        """Create sample product data"""
        products_data = [
            {
                "id": 1,
                "name": "Nike Air Zoom Pegasus Trail Running Shoes",
                "category": "Footwear",
                "price": 129.99,
                "description": "Comfortable trail running shoes with responsive zoom air cushioning, durable traction outsole, and breathable mesh upper for long-distance runs on varied terrain.",
                "features": ["trail running", "cushioning", "breathable", "durable", "long-distance"]
            },
            {
                "id": 2,
                "name": "Patagonia Houdini Windbreaker Jacket",
                "category": "Outerwear",
                "price": 99.00,
                "description": "Ultra-lightweight windproof jacket made from recycled ripstop nylon, perfect for hiking and outdoor activities with packable design.",
                "features": ["windproof", "lightweight", "hiking", "packable", "eco-friendly"]
            },
            {
                "id": 3,
                "name": "Hydro Flask 32oz Water Bottle",
                "category": "Accessories",
                "price": 44.95,
                "description": "Insulated stainless steel water bottle keeps drinks cold for 24 hours or hot for 12 hours, perfect for outdoor adventures and daily hydration.",
                "features": ["insulated", "stainless steel", "temperature control", "outdoor", "hydration"]
            },
            {
                "id": 4,
                "name": "Levi's 511 Slim Jeans",
                "category": "Clothing",
                "price": 69.50,
                "description": "Classic slim-fit jeans with comfortable stretch denim, versatile style for casual and semi-formal occasions.",
                "features": ["slim fit", "stretch", "casual", "versatile", "denim"]
            },
            {
                "id": 5,
                "name": "Apple AirPods Pro",
                "category": "Electronics",
                "price": 249.00,
                "description": "Wireless earbuds with active noise cancellation, spatial audio, and comfortable silicone tips for premium audio experience.",
                "features": ["wireless", "noise cancellation", "premium audio", "comfortable", "spatial audio"]
            },
            {
                "id": 6,
                "name": "Allbirds Tree Runners",
                "category": "Footwear",
                "price": 98.00,
                "description": "Sustainable casual sneakers made from eucalyptus tree fiber, naturally breathable and machine washable for everyday comfort.",
                "features": ["sustainable", "breathable", "casual", "machine washable", "eucalyptus fiber"]
            },
            {
                "id": 7,
                "name": "Yeti Rambler Tumbler 20oz",
                "category": "Accessories",
                "price": 29.99,
                "description": "Double-wall vacuum insulated tumbler with MagSlider lid, keeps beverages at ideal temperature for hours.",
                "features": ["vacuum insulated", "temperature retention", "durable", "magnetic lid", "beverages"]
            },
            {
                "id": 8,
                "name": "REI Co-op Merino Wool Hiking Socks",
                "category": "Clothing",
                "price": 21.95,
                "description": "Moisture-wicking merino wool blend socks with cushioned heel and toe, odor-resistant for multi-day hiking adventures.",
                "features": ["merino wool", "moisture-wicking", "cushioned", "odor-resistant", "hiking"]
            },
            {
                "id": 9,
                "name": "Anker PowerCore Portable Charger",
                "category": "Electronics",
                "price": 35.99,
                "description": "High-capacity 10000mAh portable battery pack with fast charging technology, compact design for travel and emergency power.",
                "features": ["portable", "fast charging", "high capacity", "compact", "travel"]
            },
            {
                "id": 10,
                "name": "Osprey Daylite Plus Backpack",
                "category": "Accessories",
                "price": 65.00,
                "description": "Versatile daypack with multiple compartments, hydration sleeve, and comfortable shoulder straps for hiking and daily use.",
                "features": ["versatile", "multiple compartments", "hydration compatible", "comfortable", "hiking"]
            }
        ]
        
        return [Product(**data) for data in products_data]


class PickleCacheService:
    """Pickle-based caching implementation"""
    
    def save(self, key: str, data: any, path: Path) -> None:
        """Save data to cache"""
        cache_path = path / f"{key}.pkl"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(cache_path, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"Cached data for key: {key}")
    
    def load(self, key: str, path: Path) -> Optional[any]:
        """Load data from cache"""
        cache_path = path / f"{key}.pkl"
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        return None
    
    def exists(self, key: str, path: Path) -> bool:
        """Check if cache exists"""
        cache_path = path / f"{key}.pkl"
        return cache_path.exists()


class ProductRecommendationService:
    """Main service orchestrating the recommendation pipeline"""
    
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        product_repository: ProductRepository,
        cache_service: CacheService,
        formatter: RecommendationFormatter,
        cache_path: Path = Path("cache")
    ):
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._product_repository = product_repository
        self._cache_service = cache_service
        self._formatter = formatter
        self._cache_path = cache_path
        self._products: List[Product] = []
        self._is_initialized = False
    
    def initialize(self) -> None:
        """Initialize the recommendation system"""
        if self._is_initialized:
            return
        
        if self._load_from_cache():
            self._is_initialized = True
            return
        
        self._build_embeddings()
        self._save_to_cache()
        self._is_initialized = True
        logger.info("Recommendation system initialized successfully")
    
    def get_recommendations(self, request: RecommendationRequest) -> str:
        """Get formatted recommendations for a query"""
        if not self._is_initialized:
            raise ValueError("Service not initialized. Call initialize() first.")
        
        search_results = self._search_products(request)
        return self._formatter.format_recommendations(search_results, request.query)
    
    def search_products(self, request: RecommendationRequest) -> List[SearchResult]:
        """Get raw search results"""
        if not self._is_initialized:
            raise ValueError("Service not initialized. Call initialize() first.")
        
        return self._search_products(request)
    
    def get_system_stats(self) -> Dict:
        """Get system statistics"""
        return {
            "total_products": len(self._products),
            "embedding_dimension": getattr(self._embedding_service, '_dimension', 'Unknown'),
            "is_initialized": self._is_initialized,
            "cache_path": str(self._cache_path)
        }
    
    def _search_products(self, request: RecommendationRequest) -> List[SearchResult]:
        """Internal search implementation"""
        if request.top_k <= 0:
            return []
        
        query_embedding = self._embedding_service.encode([request.query])
        
        scores, indices = self._vector_store.search(query_embedding, request.top_k)
        
        results = []
        for score, idx in zip(scores, indices):
            if score >= request.min_similarity:
                product = self._products[idx]
                results.append(SearchResult(product=product, similarity_score=float(score)))
        
        return results
    
    def _build_embeddings(self) -> None:
        """Build embeddings from scratch"""
        logger.info("Building embeddings from scratch")
        
        self._products = self._product_repository.get_all_products()
        texts = [product.get_searchable_text() for product in self._products]
        
        embeddings = self._embedding_service.encode(texts, show_progress_bar=True)
        self._vector_store.add_embeddings(embeddings)
    
    def _save_to_cache(self) -> None:
        """Save current state to cache"""
        self._cache_path.mkdir(parents=True, exist_ok=True)
        
        index_path = self._cache_path / "vector_index.faiss"
        self._vector_store.save(index_path)
        
        self._cache_service.save("products", self._products, self._cache_path)
    
    def _load_from_cache(self) -> bool:
        """Load state from cache"""
        index_path = self._cache_path / "vector_index.faiss"
        
        if not (self._vector_store.load(index_path) and 
                self._cache_service.exists("products", self._cache_path)):
            return False
        
        cached_products = self._cache_service.load("products", self._cache_path)
        if cached_products:
            self._products = cached_products
            logger.info("Loaded system state from cache")
            return True
        
        return False