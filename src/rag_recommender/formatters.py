from typing import List
from rag_recommender.domain import SearchResult


class StandardRecommendationFormatter:
    """Standard formatter for recommendation output"""
    
    def format_recommendations(self, results: List[SearchResult], query: str) -> str:
        """Format search results into readable recommendations"""
        if not results:
            return "No matching products found."
        
        top_k = len(results)
        output = f"Based on your search for '{query}', here are my top {top_k} personalized recommendations:\n\n"
        
        for i, result in enumerate(results, 1):
            product = result.product
            similarity_pct = int(result.similarity_score * 100)
            
            output += f"**{i}. {product.name}** (${product.price:.2f})\n"
            output += f"   Match Score: {similarity_pct}%\n"
            output += f"   Why it fits: {product.description[:100]}...\n"
            output += f"   Key Features: {', '.join(product.features[:3])}\n\n"
        
        return output