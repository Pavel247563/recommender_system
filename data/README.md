# 📊 Данные для рекомендательной системы

## Необходимые файлы

### 1. transactions.csv (ОБЯЗАТЕЛЬНО)
Формат:
user_id,product_id,reordered,order_id,order_number,order_dow,order_hour_of_day,days_since_prior_order
1,196,1,2539329,1,2,8,NaN
1,14084,1,2539329,1,2,8,NaN

Минимальные колонки: `user_id`, `product_id`

### 2. products.csv (ОПЦИОНАЛЬНО)
Формат:
product_id,product_name,aisle_id,department_id,aisle,department
1,Chocolate Sandwich Cookies,61,19,cookies cakes,household
2,All-Seasons Salt,104,13,spices seasonings,pantry

## Для тестирования
Используйте `sample_transactions.csv` для быстрой проверки работы системы.