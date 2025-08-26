import pytest
import tempfile
from pathlib import Path

from rag_recommender.factories import RecommendationServiceFactory
from rag_recommender.domain import RecommendationRequest, ModelSize


class TestRecommendationPipeline:
    """Test the complete recommendation pipeline"""
    
    def setup_method(self):
        """Set up test environment"""
        self.temp_dir = tempfile.mkdtemp()
        self.cache_path = Path(self.temp_dir) / "test_cache"
        
    def teardown_method(self):
        """Clean up test environment"""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    @pytest.mark.slow
    def test_full_pipeline_initialization(self):
        """Test complete pipeline initialization (slow due to model loading)"""
        service = RecommendationServiceFactory.create_service(
            model_size=ModelSize.MINI,
            cache_path=self.cache_path
        )
        
        service.initialize()
        
        assert service._is_initialized
        assert len(service._products) > 0
        
        request = RecommendationRequest(query="running shoes", top_k=3)
        recommendations = service.get_recommendations(request)
        
        assert isinstance(recommendations, str)
        assert len(recommendations) > 0
    
    @pytest.mark.slow
    def test_search_with_different_queries(self):
        """Test search with various query types"""
        service = RecommendationServiceFactory.create_default_service()
        service.initialize()
        
        test_queries = [
            "comfortable shoes",
            "water bottle",
            "hiking gear",
            "wireless earbuds",
            "sustainable clothing"
        ]
        
        for query in test_queries:
            request = RecommendationRequest(query=query, top_k=2)
            results = service.search_products(request)
            
            assert len(results) >= 0
            assert len(results) <= 2
            
            for result in results:
                assert 0 <= result.similarity_score <= 1
    
    def test_similarity_filtering(self):
        """Test similarity score filtering"""
        service = RecommendationServiceFactory.create_default_service()
        service.initialize()
        
        request_high = RecommendationRequest(
            query="running shoes", 
            top_k=5, 
            min_similarity=0.8
        )
        results_high = service.search_products(request_high)
        
        request_low = RecommendationRequest(
            query="running shoes", 
            top_k=5, 
            min_similarity=0.1
        )
        results_low = service.search_products(request_low)
        
        assert len(results_low) >= len(results_high)
        
        for result in results_high:
            assert result.similarity_score >= 0.8
    
    def test_cache_persistence(self):
        """Test that cache is properly saved and loaded"""
        service1 = RecommendationServiceFactory.create_service(
            model_size=ModelSize.MINI,
            cache_path=self.cache_path
        )
        service1.initialize()
        
        assert (self.cache_path / "vector_index.faiss").exists()
        assert (self.cache_path / "products.pkl").exists()
        
        service2 = RecommendationServiceFactory.create_service(
            model_size=ModelSize.MINI,
            cache_path=self.cache_path
        )
        service2.initialize()
        
        assert len(service1._products) == len(service2._products)
        assert service1._products[0].id == service2._products[0].id
    
    def test_system_stats(self):
        """Test system statistics reporting"""
        service = RecommendationServiceFactory.create_default_service()
        service.initialize()
        
        stats = service.get_system_stats()
        
        assert "total_products" in stats
        assert "is_initialized" in stats
        assert "cache_path" in stats
        
        assert stats["total_products"] > 0
        assert stats["is_initialized"] is True
    
    def test_edge_cases(self):
        """Test edge cases and error conditions"""
        service = RecommendationServiceFactory.create_default_service()
        service.initialize()
        
        request_empty = RecommendationRequest(query="", top_k=3)
        results_empty = service.search_products(request_empty)
        assert isinstance(results_empty, list)
        
        request_specific = RecommendationRequest(
            query="quantum flux capacitor", 
            top_k=3,
            min_similarity=0.9
        )
        results_specific = service.search_products(request_specific)
        assert len(results_specific) == 0
        
        request_zero = RecommendationRequest(query="shoes", top_k=0)
        results_zero = service.search_products(request_zero)
        assert len(results_zero) == 0


@pytest.mark.slow
class TestPerformance:
    """Performance tests for the recommendation system"""
    
    def test_initialization_time(self):
        """Test that initialization completes in reasonable time"""
        import time
        
        start_time = time.time()
        service = RecommendationServiceFactory.create_default_service()
        service.initialize()
        initialization_time = time.time() - start_time
        
        assert initialization_time < 30, f"Initialization took {initialization_time:.2f}s"
    
    def test_search_response_time(self):
        """Test that searches complete quickly"""
        import time
        
        service = RecommendationServiceFactory.create_default_service()
        service.initialize()
        
        request = RecommendationRequest(query="comfortable shoes", top_k=3)
        
        start_time = time.time()
        service.search_products(request)
        search_time = time.time() - start_time
        
        assert search_time < 3, f"Search took {search_time:.2f}s"
    
    def test_multiple_concurrent_searches(self):
        """Test multiple searches in succession"""
        service = RecommendationServiceFactory.create_default_service()
        service.initialize()
        
        queries = [
            "running shoes", 
            "water bottle", 
            "hiking jacket", 
            "wireless earbuds",
            "casual jeans"
        ]
        
        import time
        start_time = time.time()
        
        for query in queries:
            request = RecommendationRequest(query=query, top_k=2)
            results = service.search_products(request)
            assert isinstance(results, list)
        
        total_time = time.time() - start_time
        avg_time_per_search = total_time / len(queries)
        
        assert avg_time_per_search < 0.5, f"Average search time: {avg_time_per_search:.2f}s"
