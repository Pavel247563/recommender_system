"""
Interactive Menu for Retail Recommender System
Интерактивное меню для управления рекомендательной системой
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import os
import sys
from datetime import datetime
from timeit import default_timer as timer
from .recommender import RetailRecommenderSystem


class RecommenderMenu:
    """
    Интерактивное меню для управления рекомендательной системой
    
    Предоставляет пользовательский интерфейс для:
    - Инициализации и загрузки моделей
    - Получения рекомендаций
    - Управления данными
    - Администрирования системы
    """
    
    def __init__(self, data_dir: Union[str, Path], models_dir: Union[str, Path] = None):
        """
        Инициализация меню
        
        Args:
            data_dir (Union[str, Path]): Директория с данными
            models_dir (Union[str, Path], optional): Директория для моделей
        """
        self.data_dir = Path(data_dir)
        
        if models_dir is None:
            self.models_dir = self.data_dir / "models"
        else:
            self.models_dir = Path(models_dir)
        
        # Создаем директории если их нет
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self.recommender = None
        self.current_model_path = None
    
    # ... (остальной код меню с комментариями) ...
    # Вставьте сюда весь код класса RecommenderMenu из предыдущего ответа
    # Добавьте подробные комментарии к каждому методу