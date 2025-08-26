# 🛍️ RAG Product Recommender

A production-ready RAG (Retrieval-Augmented Generation) system for product recommendations, demonstrating SOLID principles and clean architecture in ML systems.

## 🚀 Quick Start

### Installation
```bash
# Clone and setup
git clone <repository-url>
cd RAG-ProductRecommender

# Activate virtual environment
source rag_env/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e src/
```

### Run the Application
```bash
streamlit run src/rag_recommender/main.py
```

## 🧪 Testing

We provide comprehensive testing approaches:

### Quick Testing
```bash
# Run fast unit tests
python test_runner.py fast

# Run all tests
python test_runner.py all

# Manual testing via UI
streamlit run src/rag_recommender/main.py
```

### Detailed Testing Guide
See [TESTING.md](TESTING.md) for complete testing instructions including:
- Manual UI testing scenarios
- Automated unit and integration tests  
- Performance benchmarking
- Load testing procedures

## 🏗️ Architecture

Built with SOLID principles:
- **Single Responsibility:** Each class has one purpose
- **Open/Closed:** Extensible without modification
- **Liskov Substitution:** Interface compliance
- **Interface Segregation:** Focused protocols
- **Dependency Inversion:** Abstract dependencies

## 🎯 Features

- ⚡ Sub-second search response time
- 🔒 Privacy-focused (local processing)
- 💰 Cost-effective (no API calls)
- 📊 Contextual recommendations
- 🧪 Comprehensive test suite