
import pytest


def pytest_configure(config):
    """Configure pytest with custom markers"""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )


@pytest.fixture(scope="session")
def sample_products():
    """Fixture providing sample products for testing"""
    from rag_recommender.domain import Product
    
    return [
        Product(
            id=1,
            name="Test Running Shoes",
            category="Footwear",
            price=99.99,
            description="Comfortable running shoes for daily training",
            features=["running", "comfortable", "breathable"]
        ),
        Product(
            id=2,
            name="Test Water Bottle",
            category="Accessories",
            price=24.99,
            description="Insulated water bottle for outdoor activities",
            features=["insulated", "outdoor", "portable"]
        )
    ]


@pytest.fixture
def temp_cache_dir():
    """Fixture providing temporary cache directory"""
    import tempfile
    import shutil
    from pathlib import Path
    
    temp_dir = tempfile.mkdtemp()
    cache_path = Path(temp_dir) / "test_cache"
    
    yield cache_path
    
    # Cleanup
    shutil.rmtree(temp_dir)


@pytest.fixture
def mock_embedding_service():
    """Fixture providing mocked embedding service"""
    from unittest.mock import Mock
    import numpy as np
    
    mock = Mock()
    mock.encode.return_value = np.random.random((2, 384)).astype(np.float32)
    return mock


@pytest.fixture
def mock_vector_store():
    """Fixture providing mocked vector store"""
    from unittest.mock import Mock
    import numpy as np
    
    mock = Mock()
    mock.search.return_value = (
        np.array([0.9, 0.8]),  # scores
        np.array([0, 1])       # indices
    )
    mock.load.return_value = True
    return mock
