import subprocess
import sys
import argparse
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle output"""
    print(f"\n🧪 {description}")
    print(f"Running: {' '.join(cmd)}")
    print("-" * 50)
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed with exit code {e.returncode}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Run tests for RAG Product Recommender")
    parser.add_argument(
        "test_type", 
        choices=["unit", "integration", "all", "fast"],
        help="Type of tests to run"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    project_root = Path(__file__).parent
    
    print(f"🚀 RAG Product Recommender Test Runner")
    print(f"Project root: {project_root}")
    print(f"Test type: {args.test_type}")
    
    base_cmd = [sys.executable, "-m", "pytest"]
    
    if args.verbose:
        base_cmd.append("-v")
    
    success = True
    
    if args.test_type == "unit":
        cmd = base_cmd + ["-m", "not slow", "tests/test_domain.py", "tests/test_services.py"]
        success = run_command(cmd, "Unit Tests")
        
    elif args.test_type == "integration":
        cmd = base_cmd + ["tests/test_integration.py"]
        success = run_command(cmd, "Integration Tests")
        
    elif args.test_type == "fast":
        cmd = base_cmd + ["-m", "not slow"]
        success = run_command(cmd, "Fast Tests")
        
    elif args.test_type == "all":
        cmd = base_cmd + ["tests/"]
        success = run_command(cmd, "All Tests")
    
    if success:
        print("\n🎉 All tests completed successfully!")
        sys.exit(0)
    else:
        print("\n💥 Some tests failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
