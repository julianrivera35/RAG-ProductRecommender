from setuptools import setup, find_packages

setup(
    name="rag-recommender",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.48.1",
        "sentence-transformers>=5.1.0",
        "faiss-cpu>=1.12.0",
        "pandas>=2.3.2",
        "numpy>=2.3.2",
    ],
    python_requires=">=3.8",
)
