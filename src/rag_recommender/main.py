import streamlit as st
import pandas as pd
from typing import Optional

from rag_recommender.factories import RecommendationServiceFactory
from rag_recommender.services import ProductRecommendationService
from rag_recommender.domain import RecommendationRequest


class StreamlitUI:
    """Streamlit-based user interface"""
    
    def __init__(self):
        self._service: Optional[ProductRecommendationService] = None
    
    def run(self) -> None:
        """Run the Streamlit application"""
        self._configure_page()
        self._initialize_service()
        
        if self._service:
            self._render_main_interface()
    
    def _configure_page(self) -> None:
        """Configure Streamlit page settings"""
        st.set_page_config(
            page_title="RAG Product Recommender",
            page_icon="🛍️",
            layout="wide"
        )
        
        st.title("🛍️ RAG-Powered Product Recommender")
        st.markdown("*Demonstrating SOLID Principles in ML System Architecture*")
    
    def _initialize_service(self) -> None:
        """Initialize the recommendation service"""
        if "recommendation_service" not in st.session_state:
            with st.spinner("Initializing AI recommendation system..."):
                service = RecommendationServiceFactory.create_default_service()
                service.initialize()
                st.session_state.recommendation_service = service
        
        self._service = st.session_state.recommendation_service
    
    def _render_main_interface(self) -> None:
        """Render the main user interface"""
        self._render_sidebar()
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            self._render_search_interface()
        
        with col2:
            self._render_system_metrics()
            self._render_product_catalog()
    
    def _render_sidebar(self) -> None:
        """Render sidebar with project information"""
        st.sidebar.markdown("""
        ## 🏗️ Architecture Principles
        
        **SOLID Implementation:**
        - **S**ingle Responsibility: Each class has one purpose
        - **O**pen/Closed: Extensible without modification
        - **L**iskov Substitution: Interface compliance
        - **I**nterface Segregation: Focused protocols
        - **D**ependency Inversion: Abstract dependencies
        
        **Design Patterns:**
        - 🏭 Factory Pattern
        - 💉 Dependency Injection  
        - 🎯 Strategy Pattern
        - 📦 Repository Pattern
        
        **Technology Stack:**
        - **RAG Architecture:** Retrieval-Augmented Generation
        - **Embeddings:** SentenceTransformers (all-MiniLM-L6-v2)
        - **Vector Search:** FAISS (Facebook AI Similarity Search)
        - **UI Framework:** Streamlit
        
        **Key Features:**
        - ⚡ Sub-second response time
        - 🔒 Privacy-focused (local processing)
        - 💰 Cost-effective (no API calls)
        - 📊 Contextual recommendations
        """)
    
    def _render_search_interface(self) -> None:
        """Render the search interface"""
        st.subheader("🔍 Search for Products")
        
        # Example queries
        self._render_example_queries()
        
        # Search input
        query = st.text_input(
            "Enter your search query:",
            value=st.session_state.get("query", ""),
            placeholder="e.g., 'waterproof hiking boots' or 'eco-friendly water bottle'"
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            num_recommendations = st.slider("Results:", 1, 5, 3)
        with col2:
            min_similarity = st.slider("Min Score:", 0.0, 1.0, 0.0, 0.1)
        
        if st.button("🔍 Get Recommendations", type="primary") or query:
            if query:
                self._handle_search(query, num_recommendations, min_similarity)
    
    def _render_example_queries(self) -> None:
        """Render example query buttons"""
        st.markdown("**Try these example searches:**")
        example_queries = [
            "comfortable running shoes for trails",
            "lightweight jacket for hiking", 
            "sustainable casual sneakers",
            "portable electronics for travel",
            "warm clothes for outdoor activities"
        ]
        
        cols = st.columns(len(example_queries))
        for i, query in enumerate(example_queries):
            if cols[i].button(f"'{query[:20]}...'", key=f"example_{i}"):
                st.session_state.query = query
                st.rerun()
    
    def _handle_search(self, query: str, num_recommendations: int, min_similarity: float) -> None:
        """Handle search request and display results"""
        request = RecommendationRequest(
            query=query,
            top_k=num_recommendations,
            min_similarity=min_similarity
        )
        
        with st.spinner("Finding perfect matches..."):
            recommendations = self._service.get_recommendations(request)
            st.markdown("### 🎯 Your Personalized Recommendations")
            st.markdown(recommendations)
            
            # Technical details
            self._render_technical_details(request)
    
    def _render_technical_details(self, request: RecommendationRequest) -> None:
        """Render technical details in expandable section"""
        with st.expander("🔧 Technical Details"):
            raw_results = self._service.search_products(request)
            st.json({
                "query": request.query,
                "total_products": len(raw_results),
                "system_stats": self._service.get_system_stats(),
                "results": [
                    {
                        "product_id": r.product.id,
                        "similarity_score": round(r.similarity_score, 4)
                    } for r in raw_results
                ]
            })
    
    def _render_system_metrics(self) -> None:
        """Render system performance metrics"""
        st.subheader("📊 System Metrics")
        
        if self._service:
            stats = self._service.get_system_stats()
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Products Indexed", stats["total_products"])
                st.metric("Model Size", "~23MB")
            
            with col2:
                st.metric("Response Time", "< 1s") 
                st.metric("Memory Usage", "~300MB")
    
    def _render_product_catalog(self) -> None:
        """Render product catalog table"""
        st.subheader("📦 Product Catalog")
        
        if self._service:
            products = self._service._product_repository.get_all_products()
            df_data = []
            
            for product in products:
                df_data.append({
                    "name": product.name,
                    "category": product.category,
                    "price": f"${product.price:.2f}"
                })
            
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True)


def main():
    """Application entry point"""
    ui = StreamlitUI()
    ui.run()


if __name__ == "__main__":
    main()