# 🧪 Testing Guide for RAG Product Recommender

This guide provides comprehensive instructions for testing the RAG Product Recommender system using multiple approaches.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
# Activate virtual environment
source rag_env/bin/activate

# Install test dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e src/
```

### 2. Run Tests
```bash
# Run all fast tests (recommended for development)
python test_runner.py fast

# Run specific test types
python test_runner.py unit        # Unit tests only
python test_runner.py integration # Integration tests only  
python test_runner.py all         # All tests including slow ones
```

## 📋 Testing Approaches

### 1. **Manual Testing via Streamlit UI**

The quickest way to test the system end-to-end:

```bash
# Start the application
streamlit run src/rag_recommender/main.py
```

**Test Scenarios:**
- ✅ Try example queries in the UI
- ✅ Test with custom search terms
- ✅ Adjust number of results (1-5)
- ✅ Test similarity score filtering
- ✅ Verify recommendations make sense
- ✅ Check system metrics display
- ✅ Test edge cases (empty queries, no matches)

### 2. **Automated Unit Tests**

Fast tests for individual components:

```bash
# Run unit tests only
pytest tests/test_domain.py tests/test_services.py -v

# Or use the test runner
python test_runner.py unit
```

**Coverage:**
- ✅ Domain entities (Product, SearchResult, etc.)
- ✅ Service implementations (embedding, vector store, cache)
- ✅ Error handling and edge cases
- ✅ Data validation and immutability

### 3. **Integration Tests**

Full pipeline tests with real models:

```bash
# Run integration tests (slower due to model loading)
pytest tests/test_integration.py -v

# Or use the test runner
python test_runner.py integration
```

**Coverage:**
- ✅ Complete recommendation pipeline
- ✅ Cache persistence and loading
- ✅ Search accuracy and relevance
- ✅ Multi-query performance
- ✅ Error recovery

### 4. **Performance Testing**

Load testing and performance benchmarks:

```bash
# Run performance tests
pytest tests/test_performance.py -v

# Run standalone benchmark
python tests/test_performance.py
```

**Metrics Tested:**
- ✅ Search latency (target: <0.5s average)
- ✅ Initialization time (cold vs warm start)
- ✅ Concurrent request handling
- ✅ Memory usage and leak detection
- ✅ Sustained load performance
- ✅ Cache performance impact

## 🎯 Test Categories

### Fast Tests (`-m "not slow"`)
- Unit tests for all components
- Mocked service tests
- Domain entity validation
- **Runtime:** ~10-30 seconds

### Slow Tests (`-m "slow"`)
- Full model loading and initialization
- Complete pipeline integration
- Performance benchmarking
- Load testing scenarios
- **Runtime:** ~2-5 minutes

## 📊 Test Results Interpretation

### Performance Targets
- **Search Latency:** <0.5s average, <1.0s maximum
- **Initialization:** <60s cold start, <5s warm start
- **Throughput:** >5 searches/second under load
- **Memory:** <50MB increase during sustained use
- **Error Rate:** <1% under normal load

### Quality Metrics
- **Relevance:** Search results should match query intent
- **Coverage:** All major components tested
- **Reliability:** Tests should pass consistently
- **Maintainability:** Clear test structure and assertions

## 🐛 Debugging Test Failures

### Common Issues

**1. Model Loading Failures**
```bash
# Check if transformers library is properly installed
python -c "from sentence_transformers import SentenceTransformer; print('OK')"

# Clear cache if corrupted
rm -rf cache/
```

**2. Import Errors**
```bash
# Ensure package is installed in development mode
pip install -e src/

# Check Python path
python -c "import rag_recommender; print(rag_recommender.__file__)"
```

**3. Performance Test Failures**
```bash
# Run with verbose output to see timing details
pytest tests/test_performance.py -v -s

# Run individual performance benchmark
python tests/test_performance.py
```

**4. Cache-Related Issues**
```bash
# Clear test cache directories
find . -name "*test_cache*" -type d -exec rm -rf {} +
```

## 📈 Continuous Testing

### Development Workflow
```bash
# During development - run fast tests frequently
python test_runner.py fast

# Before committing - run all tests
python test_runner.py all

# Performance validation - run benchmarks
python tests/test_performance.py
```

### Test Organization
```
tests/
├── conftest.py           # Pytest configuration and fixtures
├── test_domain.py        # Domain entity tests
├── test_services.py      # Service implementation tests  
├── test_integration.py   # Full pipeline tests
└── test_performance.py   # Performance and load tests
```

## 🔧 Custom Test Configuration

### Pytest Configuration
```ini
# pytest.ini
[tool:pytest]
testpaths = tests
addopts = -v --tb=short --strict-markers
markers =
    slow: marks tests as slow
    integration: integration tests
    unit: unit tests
```

### Environment Variables
```bash
# Set custom cache directory for tests
export RAG_TEST_CACHE_DIR="/tmp/rag_test_cache"

# Enable debug logging
export RAG_LOG_LEVEL="DEBUG"

# Use different model for faster testing
export RAG_MODEL_SIZE="MINI"
```

## 🎉 Success Criteria

Your testing is successful when:
- ✅ All unit tests pass consistently
- ✅ Integration tests complete without errors
- ✅ Performance targets are met
- ✅ Manual UI testing shows relevant results
- ✅ No memory leaks detected
- ✅ System handles edge cases gracefully

## 🆘 Getting Help

If you encounter issues:
1. Check this testing guide
2. Review test output for specific error messages
3. Run tests with verbose output (`-v` flag)
4. Check system requirements and dependencies
5. Clear cache directories if needed
6. Run performance benchmark to validate system health

Remember: Testing is crucial for maintaining system reliability and performance. Run tests frequently during development and before deploying changes!
