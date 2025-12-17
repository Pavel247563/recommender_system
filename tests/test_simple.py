"""
Simple test for the recommender system
Простой тест для проверки работы
"""

import sys
import os

# Добавляем папку src в путь Python
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def test_import():
    """Test if we can import the recommender"""
    try:
        from src.recommender import RetailRecommenderSystem
        print("✅ Import successful!")
        return True
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False

def test_basic_functionality():
    """Test basic recommender functionality"""
    import pandas as pd
    
    # Create test data
    transactions = pd.DataFrame({
        'user_id': [1, 1, 2, 2, 3],
        'product_id': [101, 102, 101, 103, 102]
    })
    
    try:
        from src.recommender import RetailRecommenderSystem
        
        # Create and train model
        recommender = RetailRecommenderSystem(k=3)
        recommender.fit(transactions)
        
        # Test recommendations
        recommendations = recommender.recommend_for_user(1)
        
        print(f"✅ Basic functionality test passed!")
        print(f"   Recommendations for user 1: {recommendations}")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Running simple tests...")
    print("-" * 40)
    
    test1 = test_import()
    test2 = test_basic_functionality()
    
    print("-" * 40)
    if test1 and test2:
        print("✅ All tests passed!")
    else:
        print("❌ Some tests failed")