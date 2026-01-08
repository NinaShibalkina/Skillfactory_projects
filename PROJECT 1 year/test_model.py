# test_model.py
# Минимальная проверка загруженной модели
import pickle
import pandas as pd
import numpy as np

print("🔍 Проверка работы модели...")

# 1. Загружаем модель
try:
    model = pickle.load(open('model.pkl', 'rb'))
    print(f"✅ Модель загружена: {type(model).__name__}")
except Exception as e:
    print(f"❌ Ошибка загрузки модели: {e}")
    exit()

# 2. Список признаков в ТОЧНОМ порядке как при обучении
# (Скопируйте свой реальный список из 105 признаков сюда)
ALL_FEATURES = [
    'Среднесписочная численность работников', 'Выручка, RUB', 'Себестоимость продаж, RUB', 
 'Валовая прибыль (убыток), RUB', 'Прибыль (убыток) от продажи, RUB', 'Доходы от участия в других организациях, RUB', 
 'Проценты к получению, RUB', 'Проценты к уплате, RUB', 'Прочие доходы, RUB', 
 'Прочие расходы, RUB', 'Прибыль (убыток) до налогообложения , RUB', 
 'Расходы на содержание аппарата управления, RUB', 'Приобретение основных средств, инвентаря и иного имущества, RUB', 
 'prev_Дебиторская задолженность, RUB', 'prev_Денежные средства и денежные эквиваленты, RUB', 
 'prev_Капитал и резервы, RUB', 'prev_Заёмные средства (краткосрочные), RUB', 'prev_Кредиторская задолженность, RUB', 
 'prev_Пассивы всего, RUB', 'возраст_фонда', 'OKOPF_70400', 'OKOPF_70401', 'OKOPF_70403', 'OKOPF_70404', 
 'region_code_03', 'region_code_04', 'region_code_05', 'region_code_06', 'region_code_07', 'region_code_09', 
 'region_code_10', 'region_code_11', 'region_code_12', 'region_code_13', 'region_code_14', 'region_code_15', 
 'region_code_16', 'region_code_17', 'region_code_18', 'region_code_19', 'region_code_20', 'region_code_21', 
 'region_code_22', 'region_code_23', 'region_code_24', 'region_code_25', 'region_code_26', 'region_code_27', 
 'region_code_28', 'region_code_29', 'region_code_30', 'region_code_31', 'region_code_32', 'region_code_33', 
 'region_code_34', 'region_code_35', 'region_code_36', 'region_code_37', 'region_code_38', 'region_code_39', 
 'region_code_40', 'region_code_41', 'region_code_42', 'region_code_43', 'region_code_44', 'region_code_45', 
 'region_code_46', 'region_code_47', 'region_code_48', 'region_code_49', 'region_code_50', 'region_code_51', 
 'region_code_52', 'region_code_53', 'region_code_54', 'region_code_55', 'region_code_56', 'region_code_57', 
 'region_code_58', 'region_code_59', 'region_code_60', 'region_code_61', 'region_code_62', 'region_code_63', 
 'region_code_64', 'region_code_65', 'region_code_66', 'region_code_67', 'region_code_68', 'region_code_69', 
 'region_code_70', 'region_code_71', 'region_code_72', 'region_code_73', 'region_code_74', 'region_code_75', 
 'region_code_76', 'region_code_77', 'region_code_78', 'region_code_79', 'region_code_87', 'region_code_91', 
 'region_code_92', 'GDP_рост_%']
 

print(f"📊 Всего признаков: {len(ALL_FEATURES)}")

# 3. Создаем тестовые данные для одного фонда
print("\n🧪 Создаем тестовый фонд...")
test_data = pd.DataFrame(0, index=[0], columns=ALL_FEATURES)

# Заполняем несколько числовых признаков (примерные значения)
test_data['Среднесписочная численность работников'] = 12
test_data['Выручка, RUB'] = 2500000
test_data['Себестоимость продаж, RUB'] = 1500000
test_data['Валовая прибыль (убыток), RUB'] = 1000000
test_data['Прибыль (убыток) от продажи, RUB'] = 500000
test_data['возраст_фонда'] = 4
test_data['GDP_рост_%'] = 2.3

# Устанавливаем категориальные признаки (one-hot encoding)
test_data['OKOPF_70403'] = 1  # Фонд
test_data['region_code_77'] = 1  # Москва

# 4. Проверяем, что все признаки есть
missing_features = [f for f in ALL_FEATURES if f not in test_data.columns]
if missing_features:
    print(f"⚠️ Отсутствуют признаки: {missing_features[:5]}...")
else:
    print("✅ Все признаки присутствуют")

# 5. Делаем предсказание
print("\n🎯 Делаем предсказание...")
try:
    prediction = model.predict(test_data)
    print(f"✅ Прогноз получен!")
    print(f"📈 Прогнозируемый сбор: {prediction[0]:,.0f} RUB")
    
    # Если это модель с вероятностями
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(test_data)
        print(f"📊 Вероятности классов: {proba}")
        
except Exception as e:
    print(f"❌ Ошибка при предсказании: {e}")
    print("\n🔧 Возможные причины:")
    print("1. Порядок признаков не совпадает с обучением")
    print("2. Модель ожидает другого формата данных")
    print("3. Пропущены обязательные признаки")

# 6. Дополнительная информация
print("\n📋 Информация о модели:")
print(f"Тип: {type(model).__name__}")

if hasattr(model, 'n_features_in_'):
    print(f"Ожидает признаков: {model.n_features_in_}")
    print(f"Наш DataFrame: {len(test_data.columns)}")

if hasattr(model, 'feature_importances_'):
    print("\n🏆 Топ-5 важных признаков:")
    importance_df = pd.DataFrame({
        'Признак': ALL_FEATURES,
        'Важность': model.feature_importances_
    }).sort_values('Важность', ascending=False).head(5)
    print(importance_df.to_string(index=False))

print("\n✨ Проверка завершена!")