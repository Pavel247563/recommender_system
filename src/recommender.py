"""
Retail Recommender System
Основной модуль рекомендательной системы для ритейла
"""

import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import joblib
from pathlib import Path
import warnings
from typing import List, Union, Optional, Dict, Any
from datetime import datetime
import os
import sys
import time
from timeit import default_timer as timer
import shutil

warnings.filterwarnings('ignore')


class RetailRecommenderSystem:
    """
    Рекомендательная система для ритейла
    
    Основной класс системы, реализующий:
    - Обучение на исторических данных
    - Генерацию персонализированных рекомендаций
    - Инкрементальное обновление данных
    - Версионирование моделей
    
    Attributes:
        k (int): Количество рекомендаций на пользователя
        popular_items (List[int]): Список популярных товаров
        user_history (dict): История покупок пользователей
        item_frequencies (dict): Частоты товаров
        products_df (pd.DataFrame): Данные о товарах
        transactions_df (pd.DataFrame): Данные о транзакциях
        model_version (str): Версия модели
        model_creation_date (str): Дата создания модели
        training_info (dict): Информация об обучении
    """
    
    def __init__(self, k: int = 10):
        """
        Инициализация рекомендательной системы
        
        Args:
            k (int): Количество рекомендаций для каждого пользователя (по умолчанию 10)
        """
        self.k = k
        self.popular_items = None
        self.user_history = None
        self.item_frequencies = None
        self.products_df = None
        self.transactions_df = None
        self.model_version = "1.0.0"
        self.model_creation_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.training_info = {}
        
    def _prepare_popular_items(self, transactions: pd.DataFrame) -> List[int]:
        """
        Подготовка списка популярных товаров
        
        Args:
            transactions (pd.DataFrame): Данные транзакций
            
        Returns:
            List[int]: Список из 100 самых популярных товаров
        """
        return transactions['product_id'].value_counts().head(100).index.tolist()
    
    def _prepare_user_history(self, transactions: pd.DataFrame) -> dict:
        """
        Подготовка истории покупок пользователей
        
        Args:
            transactions (pd.DataFrame): Данные транзакций
            
        Returns:
            dict: Словарь {user_id: [product_id1, product_id2, ...]}
        """
        return transactions.groupby('user_id')['product_id'].apply(list).to_dict()
    
    def _prepare_item_frequencies(self, transactions: pd.DataFrame) -> dict:
        """
        Подготовка частот товаров
        
        Args:
            transactions (pd.DataFrame): Данные транзакций
            
        Returns:
            dict: Словарь {product_id: frequency}
        """
        return transactions['product_id'].value_counts().to_dict()
    
    def fit(self, transactions: pd.DataFrame, products: Optional[pd.DataFrame] = None) -> 'RetailRecommenderSystem':
        """
        Обучение рекомендательной системы на предоставленных данных
        
        Args:
            transactions (pd.DataFrame): DataFrame с транзакциями
            products (pd.DataFrame, optional): DataFrame с информацией о товарах
            
        Returns:
            RetailRecommenderSystem: Обученная модель
            
        Raises:
            ValueError: Если в transactions отсутствуют необходимые колонки
        """
        print("🔄 Обучение рекомендательной системы...")
        start_time = timer()
        
        # Проверка необходимых колонок
        required_columns = {'user_id', 'product_id'}
        if not required_columns.issubset(transactions.columns):
            raise ValueError(f"В transactions должны быть колонки: {required_columns}")
        
        # Сохраняем данные
        self.transactions_df = transactions.copy()
        if products is not None:
            self.products_df = products.copy()
        
        # Подготавливаем основные структуры
        self.popular_items = self._prepare_popular_items(transactions)
        self.user_history = self._prepare_user_history(transactions)
        self.item_frequencies = self._prepare_item_frequencies(transactions)
        
        # Сохраняем информацию о тренировке
        training_time = timer() - start_time
        self.training_info = {
            'users_count': len(self.user_history),
            'items_count': len(self.item_frequencies),
            'transactions_count': len(transactions),
            'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'model_version': self.model_version,
            'training_time_seconds': round(training_time, 2)
        }
        
        print(f"✅ Модель версии {self.model_version} обучена за {training_time:.2f} сек!")
        print(f"   Пользователей: {self.training_info['users_count']:,}")
        print(f"   Товаров: {self.training_info['items_count']:,}")
        
        return self
    
    def recommend_for_user(self, user_id: int) -> List[int]:
        """
        Выдача K наиболее релевантных товаров для одного пользователя
        
        Алгоритм рекомендаций:
        1. Часто покупаемые товары пользователя
        2. Недавние покупки пользователя
        3. Популярные товары, которых нет в истории
        
        Args:
            user_id (int): Идентификатор пользователя
            
        Returns:
            List[int]: Список из K рекомендованных товаров
        """
        # Если пользователь новый - возвращаем популярные товары
        if user_id not in self.user_history:
            return self.popular_items[:self.k]
        
        user_products = self.user_history[user_id]
        
        # Стратегия рекомендаций
        product_counts = Counter(user_products)
        frequently_bought = [item for item, count in product_counts.most_common(8) if count > 1]
        
        recent_products = user_products[-3:] if len(user_products) >= 3 else user_products
        
        popular_new = [item for item in self.popular_items if item not in user_products]
        
        # Комбинируем рекомендации
        final_recommendations = []
        
        # Сначала частопокупаемые
        for item in frequently_bought:
            if item not in final_recommendations:
                final_recommendations.append(item)
        
        # Затем недавние
        for item in recent_products:
            if item not in final_recommendations:
                final_recommendations.append(item)
        
        # Затем популярные (добиваем до K)
        for item in popular_new:
            if item not in final_recommendations:
                final_recommendations.append(item)
            if len(final_recommendations) >= self.k:
                break
        
        # Если все еще меньше K, добиваем любыми популярными
        if len(final_recommendations) < self.k:
            for item in self.popular_items:
                if item not in final_recommendations and item not in user_products:
                    final_recommendations.append(item)
                if len(final_recommendations) >= self.k:
                    break
        
        return final_recommendations[:self.k]
    
    def recommend_for_users(self, user_ids: Union[List[int], np.ndarray]) -> List[List[int]]:
        """
        Выдача K наиболее релевантных товаров для массива пользователей
        
        Args:
            user_ids (Union[List[int], np.ndarray]): Массив идентификаторов пользователей
            
        Returns:
            List[List[int]]: Массив списков рекомендаций для каждого пользователя
        """
        print(f"🎯 Генерация рекомендаций для {len(user_ids):,} пользователей...")
        start_time = timer()
        
        recommendations = []
        for i, user_id in enumerate(user_ids):
            recommendations.append(self.recommend_for_user(user_id))
            
            if (i + 1) % 10000 == 0:
                elapsed = timer() - start_time
                print(f"   Обработано {i + 1:,} пользователей... ({elapsed:.1f} сек)")
        
        total_time = timer() - start_time
        print(f"✅ Рекомендации сгенерированы за {total_time:.2f} сек!")
        return recommendations
    
    def add_transactions(self, new_transactions: pd.DataFrame) -> 'RetailRecommenderSystem':
        """
        Добавление свежих данных о транзакциях с автоматическим обновлением модели
        
        Args:
            new_transactions (pd.DataFrame): Новые транзакции для добавления
            
        Returns:
            RetailRecommenderSystem: Обновленная модель
            
        Raises:
            ValueError: Если в new_transactions отсутствуют необходимые колонки
        """
        print("📥 Добавление новых транзакций...")
        start_time = timer()
        
        # Проверяем необходимые колонки
        required_columns = {'user_id', 'product_id'}
        if not required_columns.issubset(new_transactions.columns):
            raise ValueError(f"В new_transactions должны быть колонки: {required_columns}")
        
        # Добавляем новые транзакции к существующим
        if self.transactions_df is not None:
            combined_transactions = pd.concat([self.transactions_df, new_transactions], ignore_index=True)
        else:
            combined_transactions = new_transactions.copy()
        
        # Обновляем модель
        self.fit(combined_transactions, self.products_df)
        
        elapsed_time = timer() - start_time
        print(f"✅ Добавлено {len(new_transactions):,} новых транзакций за {elapsed_time:.2f} сек")
        print(f"   Всего транзакций: {len(combined_transactions):,}")
        
        return self
    
    def update_products(self, new_products: pd.DataFrame, update_method: str = 'merge') -> 'RetailRecommenderSystem':
        """
        Обновление/добавление данных о характеристиках товаров
        
        Args:
            new_products (pd.DataFrame): Новые данные о товарах
            update_method (str): Метод обновления: 'replace' или 'merge'
            
        Returns:
            RetailRecommenderSystem: Обновленная модель
            
        Raises:
            ValueError: Если в new_products отсутствует колонка 'product_id'
        """
        print("🏷️  Обновление данных о товарах...")
        
        # Проверяем необходимые колонки
        if 'product_id' not in new_products.columns:
            raise ValueError("В new_products должна быть колонка 'product_id'")
        
        if update_method == 'replace':
            self.products_df = new_products.copy()
            print(f"✅ Данные о товарах полностью заменены: {len(self.products_df)} товаров")
            
        elif update_method == 'merge':
            if self.products_df is None:
                self.products_df = new_products.copy()
            else:
                # Объединяем по product_id, новые данные имеют приоритет
                merged = pd.merge(
                    self.products_df, 
                    new_products, 
                    on='product_id', 
                    how='outer',
                    suffixes=('_old', '_new')
                )
                
                # Для колонок из new_products используем новые значения, иначе старые
                for col in new_products.columns:
                    if col != 'product_id':
                        if f'{col}_new' in merged.columns and f'{col}_old' in merged.columns:
                            merged[col] = merged[f'{col}_new'].combine_first(merged[f'{col}_old'])
                            merged = merged.drop(columns=[f'{col}_old', f'{col}_new'])
                
                self.products_df = merged
                
            print(f"✅ Данные о товарах обновлены: {len(self.products_df)} товаров")
            
        else:
            raise ValueError("update_method должен быть 'replace' или 'merge'")
        
        return self
    
    def retrain(self) -> 'RetailRecommenderSystem':
        """
        Полное переобучение рекомендательной системы на текущих данных
        
        Returns:
            RetailRecommenderSystem: Переобученная модель
            
        Raises:
            ValueError: Если нет данных транзакций для переобучения
        """
        print("🔄 Полное переобучение модели...")
        start_time = timer()
        
        if self.transactions_df is None:
            raise ValueError("Нет данных транзакций для переобучения")
        
        # Увеличиваем версию модели
        major, minor, patch = map(int, self.model_version.split('.'))
        patch += 1
        self.model_version = f"{major}.{minor}.{patch}"
        
        # Переобучаем на текущих данных
        self.fit(self.transactions_df, self.products_df)
        
        elapsed_time = timer() - start_time
        print(f"✅ Модель успешно переобучена за {elapsed_time:.2f} сек!")
        print(f"   Новая версия: {self.model_version}")
        return self
    
    def save(self, base_path: Union[str, Path]) -> Path:
        """
        Сохранение модели с версионированием
        
        Args:
            base_path (Union[str, Path]): Базовая директория для сохранения
            
        Returns:
            Path: Путь к сохраненному файлу модели
        """
        base_path = Path(base_path)
        base_path.mkdir(parents=True, exist_ok=True)
        
        # Создаем уникальное имя файла с версией
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recommender_v{self.model_version}_{timestamp}.pkl"
        filepath = base_path / filename
        
        # Сохраняем модель
        joblib.dump(self, filepath)
        
        # Создаем симлинк на последнюю версию
        latest_path = base_path / "latest_recommender.pkl"
        if latest_path.exists():
            latest_path.unlink()
        try:
            os.symlink(filename, latest_path)
        except:
            # На Windows может не работать symlink, просто копируем
            shutil.copy2(filepath, latest_path)
        
        print(f"💾 Модель сохранена: {filepath}")
        print(f"   Версия: {self.model_version}")
        print(f"   Создана: {self.model_creation_date}")
        
        return filepath
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'RetailRecommenderSystem':
        """
        Загрузка модели из файла
        
        Args:
            filepath (Union[str, Path]): Путь к файлу модели
            
        Returns:
            RetailRecommenderSystem: Загруженная модель
        """
        filepath = Path(filepath)
        print(f"📥 Загрузка модели из {filepath}...")
        start_time = timer()
        
        model = joblib.load(filepath)
        
        elapsed_time = timer() - start_time
        print(f"✅ Модель загружена за {elapsed_time:.2f} сек")
        print(f"   Версия: {model.model_version}")
        print(f"   Пользователей: {model.training_info.get('users_count', 'N/A'):,}")
        
        return model
    
    @classmethod
    def load_latest(cls, base_path: Union[str, Path]) -> 'RetailRecommenderSystem':
        """
        Загрузка последней версии модели
        
        Args:
            base_path (Union[str, Path]): Базовая директория с моделями
            
        Returns:
            RetailRecommenderSystem: Загруженная последняя модель
            
        Raises:
            FileNotFoundError: Если нет моделей в директории
        """
        base_path = Path(base_path)
        latest_path = base_path / "latest_recommender.pkl"
        
        if not latest_path.exists():
            # Ищем самую свежую модель
            model_files = list(base_path.glob("recommender_v*.pkl"))
            if not model_files:
                raise FileNotFoundError(f"Нет моделей в директории {base_path}")
            
            # Сортируем по времени создания
            model_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            latest_path = model_files[0]
        
        return cls.load(latest_path)
    
    def get_info(self) -> Dict[str, Any]:
        """
        Получение информации о модели
        
        Returns:
            dict: Словарь с информацией о модели
        """
        return {
            'model_version': self.model_version,
            'creation_date': self.model_creation_date,
            'k_recommendations': self.k,
            'training_info': self.training_info,
            'has_products_data': self.products_df is not None,
            'products_count': len(self.products_df) if self.products_df is not None else 0,
            'transactions_count': len(self.transactions_df) if self.transactions_df is not None else 0,
            'users_count': len(self.user_history) if self.user_history is not None else 0,
            'popular_items_count': len(self.popular_items) if self.popular_items is not None else 0,
            'unique_items_count': len(self.item_frequencies) if self.item_frequencies is not None else 0
        }
    
    def create_submission_file(self, user_ids: Union[List[int], np.ndarray], 
                             filepath: Union[str, Path]) -> pd.DataFrame:
        """
        Создание файла с рекомендациями для всех пользователей
        
        Args:
            user_ids (Union[List[int], np.ndarray]): Массив идентификаторов пользователей
            filepath (Union[str, Path]): Путь для сохранения файла
            
        Returns:
            pd.DataFrame: DataFrame с рекомендациями
        """
        print("📝 Создание файла с рекомендациями...")
        start_time = timer()
        
        # Генерируем рекомендации
        recommendations = self.recommend_for_users(user_ids)
        
        # Создаем DataFrame
        submission_data = []
        for user_id, recs in zip(user_ids, recommendations):
            submission_data.append({
                'user_id': int(user_id),
                'product_id': ' '.join(map(str, recs))
            })
        
        submission_df = pd.DataFrame(submission_data)
        
        # Сохраняем в CSV
        submission_df.to_csv(filepath, index=False)
        
        total_time = timer() - start_time
        print(f"✅ Файл создан: {filepath} за {total_time:.2f} сек")
        print(f"📊 Количество строк: {len(submission_df):,}")
        
        return submission_df