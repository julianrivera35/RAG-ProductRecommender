import pytest
import numpy as np
from pathlib import Path
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock

from rag_recommender.services import (
    SentenceTransformerService,
    FAISSVectorStore, 
    InMemoryProductRepository,
    PickleCacheService,
    ProductRecommendationService
)
from rag_recommender.domain import Product, RecommendationRequest, ModelSize
from rag_recommender.formatters import StandardRecommendationFormatter


class TestSentenceTransformerService:
    """Test SentenceTransformer embedding service"""
    
    @patch('rag_recommender.services.SentenceTransformer')
    def test_lazy_loading(self, mock_sentence_transformer):
        """Test that model is loaded lazily"""
        service = SentenceTransformerService(ModelSize.MINI)
        
        assert service._model is None
        
        mock_model = Mock()
        mock_sentence_transformer.return_value = mock_model
        
        model = service.model
        
        mock_sentence_transformer.assert_called_once_with("all-MiniLM-L6-v2")
        assert model == mock_model
    
    @patch('rag_recommender.services.SentenceTransformer')
    def test_encode(self, mock_sentence_transformer):
        """Test text encoding"""
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3]])
        mock_sentence_transformer.return_value = mock_model
        
        service = SentenceTransformerService(ModelSize.MINI)
        result = service.encode(["test text"])
        
        mock_model.encode.assert_called_once_with(["test text"])
        np.testing.assert_array_equal(result, np.array([[0.1, 0.2, 0.3]]))


class TestFAISSVectorStore:
    """Test FAISS vector store implementation"""
    
    def test_add_embeddings(self):
        """Test adding embeddings to store"""
        store = FAISSVectorStore()
        embeddings = np.random.random((5, 10)).astype(np.float32)
        
        store.add_embeddings(embeddings)
        
        assert store._dimension == 10
        assert store._index is not None
    
    def test_search_before_initialization(self):
        """Test search without initialization raises error"""
        store = FAISSVectorStore()
        query = np.random.random((1, 10)).astype(np.float32)
        
        with pytest.raises(ValueError, match="Vector store not initialized"):
            store.search(query, 3)
    
    def test_search_after_initialization(self):
        """Test successful search"""
        store = FAISSVectorStore()
        embeddings = np.random.random((5, 10)).astype(np.float32)
        store.add_embeddings(embeddings)
        
        query = np.random.random((1, 10)).astype(np.float32)
        scores, indices = store.search(query, 3)
        
        assert len(scores) == 3
        assert len(indices) == 3
        assert all(0 <= idx < 5 for idx in indices)
    
    def test_save_and_load(self):
        """Test saving and loading index"""
        with tempfile.TemporaryDirectory() as temp_dir:
            store1 = FAISSVectorStore()
            embeddings = np.random.random((5, 10)).astype(np.float32)
            store1.add_embeddings(embeddings)
            
            index_path = Path(temp_dir) / "test_index.faiss"
            store1.save(index_path)
            
            store2 = FAISSVectorStore()
            success = store2.load(index_path)
            
            assert success
            assert store2._index is not None


class TestInMemoryProductRepository:
    """Test in-memory product repository"""
    
    def test_get_all_products(self):
        """Test getting all products"""
        repo = InMemoryProductRepository()
        products = repo.get_all_products()
        
        assert len(products) == 10
        assert all(isinstance(p, Product) for p in products)
    
    def test_get_product_by_id(self):
        """Test getting product by ID"""
        repo = InMemoryProductRepository()
        
        product = repo.get_product_by_id(1)
        assert product is not None
        assert product.id == 1
        
        product = repo.get_product_by_id(999)
        assert product is None


class TestPickleCacheService:
    """Test pickle-based cache service"""
    
    def test_save_and_load(self):
        """Test saving and loading data"""
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_service = PickleCacheService()
            cache_path = Path(temp_dir)
            
            test_data = {"key": "value", "number": 42}
            
            cache_service.save("test_key", test_data, cache_path)
            
            loaded_data = cache_service.load("test_key", cache_path)
            
            assert loaded_data == test_data
    
    def test_load_nonexistent(self):
        """Test loading non-existent cache"""
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_service = PickleCacheService()
            cache_path = Path(temp_dir)
            
            result = cache_service.load("nonexistent_key", cache_path)
            assert result is None
    
    def test_exists(self):
        """Test cache existence check"""
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_service = PickleCacheService()
            cache_path = Path(temp_dir)
            
            assert not cache_service.exists("test_key", cache_path)
            
            cache_service.save("test_key", {"data": "value"}, cache_path)
            assert cache_service.exists("test_key", cache_path)


class TestProductRecommendationService:
    """Test main recommendation service"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.mock_embedding_service = Mock()
        self.mock_vector_store = Mock()
        self.mock_product_repository = Mock()
        self.mock_cache_service = Mock()
        self.mock_formatter = Mock()
        
        self.test_products = [
            Product(id=1, name="Product 1", category="Cat1", price=10.0, 
                   description="Description 1", features=["feature1"]),
            Product(id=2, name="Product 2", category="Cat2", price=20.0,
                   description="Description 2", features=["feature2"])
        ]
        
        self.mock_product_repository.get_all_products.return_value = self.test_products
    
    def test_initialization_without_cache(self):
        """Test initialization when no cache exists"""
        self.mock_cache_service.exists.return_value = False
        self.mock_vector_store.load.return_value = False
        
        self.mock_embedding_service.encode.return_value = np.random.random((2, 10))
        
        service = ProductRecommendationService(
            self.mock_embedding_service,
            self.mock_vector_store,
            self.mock_product_repository,
            self.mock_cache_service,
            self.mock_formatter
        )
        
        service.initialize()
        
        assert service._is_initialized
        self.mock_embedding_service.encode.assert_called_once()
        self.mock_vector_store.add_embeddings.assert_called_once()
    
    def test_initialization_with_cache(self):
        """Test initialization when cache exists"""

        self.mock_cache_service.exists.return_value = True
        self.mock_vector_store.load.return_value = True
        self.mock_cache_service.load.return_value = self.test_products
        
        service = ProductRecommendationService(
            self.mock_embedding_service,
            self.mock_vector_store,
            self.mock_product_repository,
            self.mock_cache_service,
            self.mock_formatter
        )
        
        service.initialize()
        
        assert service._is_initialized
        self.mock_embedding_service.encode.assert_not_called()
    
    def test_get_recommendations(self):
        """Test getting formatted recommendations"""
        self.mock_cache_service.exists.return_value = True
        self.mock_vector_store.load.return_value = True
        self.mock_cache_service.load.return_value = self.test_products
        
        service = ProductRecommendationService(
            self.mock_embedding_service,
            self.mock_vector_store,
            self.mock_product_repository,
            self.mock_cache_service,
            self.mock_formatter
        )
        service.initialize()
        
        self.mock_embedding_service.encode.return_value = np.array([[0.1, 0.2]])
        self.mock_vector_store.search.return_value = (
            np.array([0.9, 0.8]), 
            np.array([0, 1])
        )
        
        self.mock_formatter.format_recommendations.return_value = "Formatted recommendations"
        
        request = RecommendationRequest(query="test query", top_k=2)
        result = service.get_recommendations(request)
        
        assert result == "Formatted recommendations"
        self.mock_formatter.format_recommendations.assert_called_once()
    
    def test_search_without_initialization(self):
        """Test search before initialization raises error"""
        service = ProductRecommendationService(
            self.mock_embedding_service,
            self.mock_vector_store,
            self.mock_product_repository,
            self.mock_cache_service,
            self.mock_formatter
        )
        
        request = RecommendationRequest(query="test query")
        
        with pytest.raises(ValueError, match="Service not initialized"):
            service.get_recommendations(request)
    
    def test_get_system_stats(self):
        """Test getting system statistics"""
        service = ProductRecommendationService(
            self.mock_embedding_service,
            self.mock_vector_store,
            self.mock_product_repository,
            self.mock_cache_service,
            self.mock_formatter
        )
        
        service._products = self.test_products
        service._is_initialized = True
        
        stats = service.get_system_stats()
        
        assert stats["total_products"] == 2
        assert stats["is_initialized"] is True
        assert "cache_path" in stats
