import pytest
from src.rag_recommender.domain import Product, SearchResult, RecommendationRequest, ModelSize


class TestProduct:
    """Test Product entity"""
    
    def test_product_creation(self):
        """Test basic product creation"""
        product = Product(
            id=1,
            name="Test Product",
            category="Test Category",
            price=99.99,
            description="A test product",
            features=["feature1", "feature2"]
        )
        
        assert product.id == 1
        assert product.name == "Test Product"
        assert product.category == "Test Category"
        assert product.price == 99.99
        assert product.description == "A test product"
        assert product.features == ["feature1", "feature2"]
    
    def test_product_immutability(self):
        """Test that product is immutable"""
        product = Product(
            id=1,
            name="Test Product",
            category="Test Category",
            price=99.99,
            description="A test product",
            features=["feature1", "feature2"]
        )
        
        with pytest.raises(Exception):
            product.name = "New Name"
    
    def test_get_searchable_text(self):
        """Test searchable text generation"""
        product = Product(
            id=1,
            name="Nike Shoes",
            category="Footwear",
            price=99.99,
            description="Comfortable running shoes",
            features=["running", "comfortable"]
        )
        
        searchable_text = product.get_searchable_text()
        expected = "Nike Shoes Comfortable running shoes running comfortable Footwear"
        assert searchable_text == expected


class TestSearchResult:
    """Test SearchResult entity"""
    
    def test_search_result_creation(self):
        """Test search result creation"""
        product = Product(
            id=1,
            name="Test Product",
            category="Test Category",
            price=99.99,
            description="A test product",
            features=["feature1"]
        )
        
        result = SearchResult(product=product, similarity_score=0.85)
        assert result.product == product
        assert result.similarity_score == 0.85
    
    def test_to_dict(self):
        """Test dictionary conversion"""
        product = Product(
            id=1,
            name="Test Product",
            category="Test Category",
            price=99.99,
            description="A test product",
            features=["feature1"]
        )
        
        result = SearchResult(product=product, similarity_score=0.85)
        result_dict = result.to_dict()
        
        assert result_dict["id"] == 1
        assert result_dict["name"] == "Test Product"
        assert result_dict["similarity_score"] == 0.85


class TestRecommendationRequest:
    """Test RecommendationRequest entity"""
    
    def test_recommendation_request_creation(self):
        """Test basic request creation"""
        request = RecommendationRequest(
            query="running shoes",
            top_k=5,
            min_similarity=0.7
        )
        
        assert request.query == "running shoes"
        assert request.top_k == 5
        assert request.min_similarity == 0.7
    
    def test_recommendation_request_defaults(self):
        """Test default values"""
        request = RecommendationRequest(query="test query")
        
        assert request.query == "test query"
        assert request.top_k == 3
        assert request.min_similarity == 0.0


class TestModelSize:
    """Test ModelSize enum"""
    
    def test_model_size_values(self):
        """Test enum values"""
        assert ModelSize.MINI.value == "all-MiniLM-L6-v2"
        assert ModelSize.BASE.value == "all-mpnet-base-v2"
