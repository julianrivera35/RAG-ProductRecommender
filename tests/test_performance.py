import pytest
import time
import threading
import concurrent.futures
from typing import List
import psutil
import os

from rag_recommender.factories import RecommendationServiceFactory
from rag_recommender.domain import RecommendationRequest, ModelSize


@pytest.mark.slow
class TestPerformanceMetrics:
    """Test performance characteristics of the system"""
    
    def setup_method(self):
        """Set up performance testing"""
        self.service = RecommendationServiceFactory.create_default_service()
        self.service.initialize()
    
    def test_search_latency(self):
        """Test search response time"""
        queries = [
            "comfortable running shoes",
            "waterproof hiking jacket", 
            "wireless bluetooth earbuds",
            "insulated water bottle",
            "casual denim jeans"
        ]
        
        latencies = []
        
        for query in queries:
            start_time = time.perf_counter()
            
            request = RecommendationRequest(query=query, top_k=3)
            self.service.search_products(request)
            
            end_time = time.perf_counter()
            latency = end_time - start_time
            latencies.append(latency)
        
        avg_latency = sum(latencies) / len(latencies)
        max_latency = max(latencies)
        
        print(f"\nSearch Performance:")
        print(f"Average latency: {avg_latency:.3f}s")
        print(f"Maximum latency: {max_latency:.3f}s")
        print(f"All latencies: {[f'{l:.3f}s' for l in latencies]}")
        
        assert avg_latency < 1.0, f"Average latency too high: {avg_latency:.3f}s"
        assert max_latency < 3.0, f"Maximum latency too high: {max_latency:.3f}s"
    
    def test_memory_usage(self):
        """Test memory consumption"""
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        for i in range(50):
            request = RecommendationRequest(
                query=f"test query {i}",
                top_k=3
            )
            self.service.search_products(request)
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        print(f"\nMemory Usage:")
        print(f"Initial memory: {initial_memory:.1f} MB")
        print(f"Final memory: {final_memory:.1f} MB") 
        print(f"Memory increase: {memory_increase:.1f} MB")
        
        assert memory_increase < 50, f"Memory leak detected: {memory_increase:.1f} MB increase"
    
    def test_concurrent_searches(self):
        """Test concurrent search performance"""
        warmup_request = RecommendationRequest(query="warmup", top_k=1)
        self.service.search_products(warmup_request)
        
        def search_worker(thread_id: int, num_searches: int) -> List[float]:
            """Worker function for concurrent searches"""
            latencies = []
            
            for i in range(num_searches):
                start_time = time.perf_counter()
                
                request = RecommendationRequest(
                    query=f"thread{thread_id} search{i}",
                    top_k=2
                )
                self.service.search_products(request)
                
                end_time = time.perf_counter()
                latencies.append(end_time - start_time)
            
            return latencies
        
        num_threads = 2
        searches_per_thread = 5
        
        start_time = time.perf_counter()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(search_worker, i, searches_per_thread) 
                for i in range(num_threads)
            ]
            
            all_latencies = []
            for future in concurrent.futures.as_completed(futures):
                thread_latencies = future.result()
                all_latencies.extend(thread_latencies)
        
        total_time = time.perf_counter() - start_time
        total_searches = num_threads * searches_per_thread
        avg_latency = sum(all_latencies) / len(all_latencies)
        throughput = total_searches / total_time
        
        print(f"\nConcurrent Performance:")
        print(f"Total searches: {total_searches}")
        print(f"Total time: {total_time:.2f}s")
        print(f"Average latency: {avg_latency:.3f}s")
        print(f"Throughput: {throughput:.1f} searches/second")
        
        assert avg_latency < 1.0, f"Concurrent search latency too high: {avg_latency:.3f}s"
        assert throughput > 5, f"Throughput too low: {throughput:.1f} searches/second"
    
    def test_initialization_performance(self):
        """Test system initialization time"""
        import tempfile
        from pathlib import Path
        
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "perf_cache"
            
            start_time = time.perf_counter()
            
            service1 = RecommendationServiceFactory.create_service(
                model_size=ModelSize.MINI,
                cache_path=cache_path
            )
            service1.initialize()
            
            cold_start_time = time.perf_counter() - start_time
            
            start_time = time.perf_counter()
            
            service2 = RecommendationServiceFactory.create_service(
                model_size=ModelSize.MINI,
                cache_path=cache_path
            )
            service2.initialize()
            
            warm_start_time = time.perf_counter() - start_time
            
            print(f"\nInitialization Performance:")
            print(f"Cold start time: {cold_start_time:.2f}s")
            print(f"Warm start time: {warm_start_time:.2f}s")
            print(f"Speedup with cache: {cold_start_time/warm_start_time:.1f}x")
            
            assert cold_start_time < 60, f"Cold start too slow: {cold_start_time:.2f}s"
            assert warm_start_time < 5, f"Warm start too slow: {warm_start_time:.2f}s"
            assert warm_start_time < cold_start_time, "Cache should improve initialization time"


@pytest.mark.slow
class TestLoadTesting:
    """Load testing scenarios"""
    
    def setup_method(self):
        """Set up load testing"""
        self.service = RecommendationServiceFactory.create_default_service()
        self.service.initialize()
    
    def test_sustained_load(self):
        """Test system under sustained load"""
        duration_seconds = 30
        target_qps = 5
        
        queries = [
            "running shoes", "hiking boots", "water bottle", "jacket",
            "earbuds", "backpack", "jeans", "socks", "charger", "tumbler"
        ]
        
        start_time = time.perf_counter()
        search_count = 0
        errors = 0
        latencies = []
        
        while time.perf_counter() - start_time < duration_seconds:
            try:
                query = queries[search_count % len(queries)]
                
                search_start = time.perf_counter()
                request = RecommendationRequest(query=query, top_k=2)
                self.service.search_products(request)
                search_end = time.perf_counter()
                
                latencies.append(search_end - search_start)
                search_count += 1
                
                time.sleep(max(0, 1/target_qps - (search_end - search_start)))
                
            except Exception as e:
                errors += 1
                print(f"Error during load test: {e}")
        
        total_time = time.perf_counter() - start_time
        actual_qps = search_count / total_time
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        error_rate = errors / search_count if search_count > 0 else 1
        
        print(f"\nLoad Test Results:")
        print(f"Duration: {total_time:.1f}s")
        print(f"Total searches: {search_count}")
        print(f"Errors: {errors}")
        print(f"Actual QPS: {actual_qps:.1f}")
        print(f"Average latency: {avg_latency:.3f}s")
        print(f"Error rate: {error_rate:.1%}")
        
        assert error_rate < 0.01, f"Error rate too high: {error_rate:.1%}"
        assert avg_latency < 1.0, f"Average latency under load too high: {avg_latency:.3f}s"
        assert actual_qps >= target_qps * 0.8, f"Failed to maintain target QPS: {actual_qps:.1f}"
    
    def test_burst_traffic(self):
        """Test system handling burst traffic"""
        burst_size = 10
        
        warmup_request = RecommendationRequest(query="warmup", top_k=1)
        self.service.search_products(warmup_request)
        
        def burst_search(search_id: int) -> float:
            """Single search in burst"""
            start_time = time.perf_counter()
            
            request = RecommendationRequest(
                query=f"burst search {search_id}",
                top_k=3
            )
            self.service.search_products(request)
            
            return time.perf_counter() - start_time
        
        start_time = time.perf_counter()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=burst_size) as executor:
            futures = [
                executor.submit(burst_search, i) 
                for i in range(burst_size)
            ]
            
            latencies = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        total_time = time.perf_counter() - start_time
        avg_latency = sum(latencies) / len(latencies)
        max_latency = max(latencies)
        
        print(f"\nBurst Test Results:")
        print(f"Burst size: {burst_size}")
        print(f"Total time: {total_time:.2f}s")
        print(f"Average latency: {avg_latency:.3f}s")
        print(f"Maximum latency: {max_latency:.3f}s")
        
        assert avg_latency < 2.0, f"Burst average latency too high: {avg_latency:.3f}s"
        assert max_latency < 5.0, f"Burst maximum latency too high: {max_latency:.3f}s"
    
    def test_cache_performance(self):
        """Test cache hit performance vs cache miss"""
        import tempfile
        from pathlib import Path
        
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "cache_perf_test"
            
            service1 = RecommendationServiceFactory.create_service(
                model_size=ModelSize.MINI,
                cache_path=cache_path
            )
            
            start_time = time.perf_counter()
            service1.initialize()
            no_cache_time = time.perf_counter() - start_time
            
            service2 = RecommendationServiceFactory.create_service(
                model_size=ModelSize.MINI,
                cache_path=cache_path
            )
            
            start_time = time.perf_counter()
            service2.initialize()
            with_cache_time = time.perf_counter() - start_time
            
            speedup = no_cache_time / with_cache_time if with_cache_time > 0 else float('inf')
            
            print(f"\nCache Performance:")
            print(f"No cache initialization: {no_cache_time:.2f}s")
            print(f"With cache initialization: {with_cache_time:.2f}s")
            print(f"Cache speedup: {speedup:.1f}x")
            
            request = RecommendationRequest(query="test performance", top_k=3)
            
            service1.search_products(request)
            service2.search_products(request)
            
            start_time = time.perf_counter()
            service1.search_products(request)
            search_time_1 = time.perf_counter() - start_time
            
            start_time = time.perf_counter()
            service2.search_products(request)
            search_time_2 = time.perf_counter() - start_time
            
            print(f"Search time (no cache): {search_time_1:.3f}s")
            print(f"Search time (with cache): {search_time_2:.3f}s")
            
            assert speedup > 2, f"Cache speedup insufficient: {speedup:.1f}x"
            assert abs(search_time_1 - search_time_2) < 0.5, "Search performance shouldn't differ significantly with cache"


def run_performance_benchmark():
    """Standalone performance benchmark that can be run independently"""
    print("🚀 Running RAG Product Recommender Performance Benchmark")
    print("=" * 60)
    
    print("Initializing service...")
    start_time = time.perf_counter()
    service = RecommendationServiceFactory.create_default_service()
    service.initialize()
    init_time = time.perf_counter() - start_time
    
    print(f"✅ Service initialized in {init_time:.2f}s")
    
    benchmark_queries = [
        "comfortable running shoes for beginners",
        "waterproof hiking jacket lightweight",
        "wireless noise canceling earbuds",
        "insulated stainless steel water bottle",
        "sustainable casual clothing denim"
    ]
    
    print(f"\n📊 Running benchmark with {len(benchmark_queries)} queries...")
    
    all_latencies = []
    for i, query in enumerate(benchmark_queries, 1):
        start_time = time.perf_counter()
        
        request = RecommendationRequest(query=query, top_k=3)
        results = service.search_products(request)
        
        latency = time.perf_counter() - start_time
        all_latencies.append(latency)
        
        print(f"Query {i}: {latency:.3f}s ({len(results)} results)")
    
    avg_latency = sum(all_latencies) / len(all_latencies)
    min_latency = min(all_latencies)
    max_latency = max(all_latencies)
    
    print(f"\n📈 Performance Summary:")
    print(f"Average latency: {avg_latency:.3f}s")
    print(f"Minimum latency: {min_latency:.3f}s")
    print(f"Maximum latency: {max_latency:.3f}s")
    print(f"Throughput: {len(benchmark_queries)/sum(all_latencies):.1f} queries/second")
    
    stats = service.get_system_stats()
    print(f"\n🔧 System Statistics:")
    print(f"Total products indexed: {stats['total_products']}")
    print(f"Cache path: {stats['cache_path']}")
    
    print("\n✅ Benchmark completed!")


if __name__ == "__main__":
    run_performance_benchmark()
