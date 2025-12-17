"""
Quick Start Guide for Retail Recommender System
Быстрый старт для рекомендательной системы
"""

import pandas as pd
from pathlib import Path

def main():
    print("=" * 60)
    print("🚀 БЫСТРЫЙ СТАРТ: РЕКОМЕНДАТЕЛЬНАЯ СИСТЕМА")
    print("=" * 60)
    
    # 1. Check if data exists
    data_dir = Path("data")
    
    if not data_dir.exists():
        print("❌ Папка 'data' не найдена!")
        print("Создайте папку 'data' и добавьте туда:")
        print("  - transactions.csv (обязательно)")
        print("  - products.csv (опционально)")
        return
    
    # 2. Try to load data
    try:
        print("\n📊 Загрузка данных...")
        
        transactions_path = data_dir / "transactions.csv"
        if not transactions_path.exists():
            print(f"❌ Файл не найден: {transactions_path}")
            print("Скачайте transactions.csv и поместите в папку 'data'")
            return
        
        transactions = pd.read_csv(transactions_path)
        print(f"✅ Загружено транзакций: {len(transactions):,}")
        
        # Check for products file
        products_path = data_dir / "products.csv"
        if products_path.exists():
            products = pd.read_csv(products_path)
            print(f"✅ Загружено товаров: {len(products)}")
        else:
            products = None
            print("ℹ️  Файл products.csv не найден (продолжаем без него)")
        
    except Exception as e:
        print(f"❌ Ошибка загрузки данных: {e}")
        return
    
    # 3. Import and use recommender
    try:
        print("\n🔄 Импорт рекомендательной системы...")
        
        # Импортируем нашу систему
        from src.recommender import RetailRecommenderSystem
        
        # Создаем и обучаем модель
        print("🎯 Создание и обучение модели...")
        recommender = RetailRecommenderSystem(k=10)
        recommender.fit(transactions, products)
        
        # Пример рекомендаций
        print("\n📈 Пример работы системы:")
        
        # Рекомендации для первого пользователя
        first_user = transactions['user_id'].iloc[0]
        recommendations = recommender.recommend_for_user(first_user)
        print(f"👤 Пользователь {first_user}: {recommendations}")
        
        # Информация о модели
        info = recommender.get_info()
        print(f"\n📊 Информация о модели:")
        print(f"  • Пользователей: {info['users_count']:,}")
        print(f"  • Уникальных товаров: {info['unique_items_count']:,}")
        print(f"  • Версия модели: {info['model_version']}")
        
        # Сохранение модели
        print("\n💾 Сохранение модели...")
        models_dir = data_dir / "models"
        models_dir.mkdir(exist_ok=True)
        model_path = recommender.save(models_dir)
        print(f"✅ Модель сохранена: {model_path.name}")
        
        print("\n" + "=" * 60)
        print("🎉 СИСТЕМА УСПЕШНО ЗАПУЩЕНА!")
        print("=" * 60)
        
        print("\n📚 Что дальше:")
        print("1. Запустите меню: python -m src.menu")
        print("2. Или используйте модель в своем коде")
        print("3. Проверьте файл submission.csv в папке data/")
        
    except ImportError as e:
        print(f"❌ Ошибка импорта: {e}")
        print("Убедитесь что файлы в папке src/ созданы правильно")
    except Exception as e:
        print(f"❌ Ошибка при работе системы: {e}")

if __name__ == "__main__":
    main()