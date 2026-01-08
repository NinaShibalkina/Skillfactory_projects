# Streamlit app.py
import streamlit as st
import joblib
import pandas as pd
import pickle

# Загрузка модели
try:
    model = pickle.load(open('model.pkl', 'rb'))
    st.success("✅ Модель успешно загружена")
except:
    st.error("❌ Файл model.pkl не найден. Сначала обучите и сохраните модель.")
    st.stop()

# ПРАВИЛЬНЫЙ список признаков в ТОЧНОМ порядке
ALL_FEATURE_NAMES = [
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
    'region_code_92', 'GDP_рост_%'
]

st.title("📈 Предсказание сбора средств для фонда")

with st.form("input_form"):
    # Секция 1: Балансовые показатели на начало года
    st.header("1. Балансовые показатели на начало года")
    col1, col2 = st.columns(2)
    
    with col1:
        prev_debt = st.number_input("Дебиторская задолженность, RUB", min_value=0, value=0, key='prev_debt')
        prev_cash = st.number_input("Денежные средства и денежные эквиваленты, RUB", min_value=0, value=0, key='prev_cash')
        prev_capital = st.number_input("Капитал и резервы, RUB", min_value=0, value=0, key='prev_capital')
    
    with col2:
        prev_short_loan = st.number_input("Заёмные средства (краткосрочные), RUB", min_value=0, value=0, key='prev_short_loan')
        prev_creditor = st.number_input("Кредиторская задолженность, RUB", min_value=0, value=0, key='prev_creditor')
        prev_liabilities = st.number_input("Пассивы всего, RUB", min_value=0, value=0, key='prev_liabilities')

    # Секция 2: Планируемые показатели по коммерческой деятельности
    st.header("2. Планируемые показатели по коммерческой деятельности")
    col1, col2 = st.columns(2)
    
    with col1:
        revenue = st.number_input("Выручка, RUB", min_value=0, value=0, key='revenue')
        cost = st.number_input("Себестоимость продаж, RUB", min_value=0, value=0, key='cost')
        gross_profit = st.number_input("Валовая прибыль (убыток), RUB", value=0, key='gross_profit')
        sales_profit = st.number_input("Прибыль (убыток) от продажи, RUB", value=0, key='sales_profit')
        participation_income = st.number_input("Доходы от участия в других организациях, RUB", value=0, key='participation_income')
    
    with col2:
        interest_receivable = st.number_input("Проценты к получению, RUB", value=0, key='interest_receivable')
        interest_payable = st.number_input("Проценты к уплате, RUB", value=0, key='interest_payable')
        other_income = st.number_input("Прочие доходы, RUB", value=0, key='other_income')
        other_expenses = st.number_input("Прочие расходы, RUB", value=0, key='other_expenses')
        profit_before_tax = st.number_input("Прибыль (убыток) до налогообложения, RUB", value=0, key='profit_before_tax')

    # Секция 3: Планируемое целевое использование средств
    st.header("3. Планируемое целевое использование средств")
    col1, col2 = st.columns(2)
    
    with col1:
        management_costs = st.number_input("Расходы на содержание аппарата управления, RUB", min_value=0, value=0, key='management_costs')
        assets_purchase = st.number_input("Приобретение основных средств, инвентаря и иного имущества, RUB", min_value=0, value=0, key='assets_purchase')
    
    with col2:
        employees = st.number_input("Среднесписочная численность работников", min_value=1, value=10, key='employees')
        fund_age = st.number_input("Возраст фонда (лет)", min_value=0, value=3, key='fund_age')
        gdp_growth = st.slider("Прогноз роста ВВП, %", -5.0, 10.0, 2.0, 0.1, key='gdp_growth')

    # Секция 4: Регион
    st.header("4. Регион фонда")
    
    regions = {
        '03': 'Республика Бурятия', '04': 'Республика Алтай', '05': 'Республика Дагестан',
        '06': 'Республика Ингушетия', '07': 'Кабардино-Балкарская Республика',
        '09': 'Карачаево-Черкесская Республика', '10': 'Республика Карелия',
        '11': 'Республика Коми', '12': 'Республика Марий Эл', '13': 'Республика Мордовия',
        '14': 'Республика Саха (Якутия)', '15': 'Республика Северная Осетия — Алания',
        '16': 'Республика Татарстан', '17': 'Республика Тыва', '18': 'Удмуртская Республика',
        '19': 'Республика Хакасия', '20': 'Чеченская Республика', '21': 'Чувашская Республика',
        '22': 'Алтайский край', '23': 'Краснодарский край', '24': 'Красноярский край',
        '25': 'Приморский край', '26': 'Ставропольский край', '27': 'Хабаровский край',
        '28': 'Амурская область', '29': 'Архангельская область', '30': 'Астраханская область',
        '31': 'Белгородская область', '32': 'Брянская область', '33': 'Владимирская область',
        '34': 'Волгоградская область', '35': 'Вологодская область', '36': 'Воронежская область',
        '37': 'Ивановская область', '38': 'Иркутская область', '39': 'Калининградская область',
        '40': 'Калужская область', '41': 'Камчатский край', '42': 'Кемеровская область',
        '43': 'Кировская область', '44': 'Костромская область', '45': 'Курганская область',
        '46': 'Курская область', '47': 'Ленинградская область', '48': 'Липецкая область',
        '49': 'Магаданская область', '50': 'Московская область', '51': 'Мурманская область',
        '52': 'Нижегородская область', '53': 'Новгородская область', '54': 'Новосибирская область',
        '55': 'Омская область', '56': 'Оренбургская область', '57': 'Орловская область',
        '58': 'Пензенская область', '59': 'Пермский край', '60': 'Псковская область',
        '61': 'Ростовская область', '62': 'Рязанская область', '63': 'Самарская область',
        '64': 'Саратовская область', '65': 'Сахалинская область', '66': 'Свердловская область',
        '67': 'Смоленская область', '68': 'Тамбовская область', '69': 'Тверская область',
        '70': 'Томская область', '71': 'Тульская область', '72': 'Тюменская область',
        '73': 'Ульяновская область', '74': 'Челябинская область', '75': 'Забайкальский край',
        '76': 'Ярославская область', '77': 'Москва', '78': 'Санкт-Петербург',
        '79': 'Еврейская автономная область', '87': 'Чукотский автономный округ',
        '91': 'Республика Крым', '92': 'Севастополь'
    }
    
    selected_region = st.selectbox(
        "Выберите регион",
        options=list(regions.keys()),
        format_func=lambda x: f"{x} - {regions[x]}",
        index=list(regions.keys()).index('77') if '77' in regions else 0,
        key='region'
    )

    # Секция 5: ОКОПФ
    st.header("5. Организационно-правовая форма (ОКОПФ)")
    
    okopf_types = {
        '70400': 'Некоммерческие организации',
        '70401': 'Общественные организации',
        '70403': 'Фонды',
        '70404': 'Учреждения'
    }
    
    selected_okopf = st.selectbox(
        "Выберите ОКОПФ",
        options=list(okopf_types.keys()),
        format_func=lambda x: f"{x} - {okopf_types[x]}",
        key='okopf'
    )

    submitted = st.form_submit_button("Рассчитать прогноз", type='primary')

if submitted:
    try:
        # Создаем словарь с данными в ПРАВИЛЬНОМ порядке
        features_dict = {}
        
        # Заполняем ВСЕ признаки в том же порядке как в ALL_FEATURE_NAMES
        features_dict['Среднесписочная численность работников'] = employees
        features_dict['Выручка, RUB'] = revenue
        features_dict['Себестоимость продаж, RUB'] = cost
        features_dict['Валовая прибыль (убыток), RUB'] = gross_profit
        features_dict['Прибыль (убыток) от продажи, RUB'] = sales_profit
        features_dict['Доходы от участия в других организациях, RUB'] = participation_income
        features_dict['Проценты к получению, RUB'] = interest_receivable
        features_dict['Проценты к уплате, RUB'] = interest_payable
        features_dict['Прочие доходы, RUB'] = other_income
        features_dict['Прочие расходы, RUB'] = other_expenses
        features_dict['Прибыль (убыток) до налогообложения , RUB'] = profit_before_tax
        features_dict['Расходы на содержание аппарата управления, RUB'] = management_costs
        features_dict['Приобретение основных средств, инвентаря и иного имущества, RUB'] = assets_purchase
        features_dict['prev_Дебиторская задолженность, RUB'] = prev_debt
        features_dict['prev_Денежные средства и денежные эквиваленты, RUB'] = prev_cash
        features_dict['prev_Капитал и резервы, RUB'] = prev_capital
        features_dict['prev_Заёмные средства (краткосрочные), RUB'] = prev_short_loan
        features_dict['prev_Кредиторская задолженность, RUB'] = prev_creditor
        features_dict['prev_Пассивы всего, RUB'] = prev_liabilities
        features_dict['возраст_фонда'] = fund_age
        
        # OKOPF признаки
        for okopf in ['70400', '70401', '70403', '70404']:
            features_dict[f'OKOPF_{okopf}'] = 1 if okopf == selected_okopf else 0
        
        # Регионы
        for region_code in ['03', '04', '05', '06', '07', '09', '10', '11', '12', '13', '14', '15', 
                           '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', 
                           '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', 
                           '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '50', '51', 
                           '52', '53', '54', '55', '56', '57', '58', '59', '60', '61', '62', '63', 
                           '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75', 
                           '76', '77', '78', '79', '87', '91', '92']:
            features_dict[f'region_code_{region_code}'] = 1 if region_code == selected_region else 0
        
        # GDP в КОНЦЕ списка (последний признак)
        features_dict['GDP_рост_%'] = gdp_growth
        
        # Проверяем, что все признаки есть
        if len(features_dict) != len(ALL_FEATURE_NAMES):
            st.warning(f"Количество признаков не совпадает: {len(features_dict)} vs {len(ALL_FEATURE_NAMES)}")
        
        # Создаем DataFrame с правильным порядком колонок
        features_df = pd.DataFrame([features_dict])[ALL_FEATURE_NAMES]
        
        # Делаем предсказание
        prediction = model.predict(features_df)[0]
        
        # Выводим результат
        st.success(f"## 📊 Прогнозируемый сбор: **{prediction:,.0f} RUB**")
        
        # Визуализация
        st.divider()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Выручка", f"{revenue:,.0f} RUB")
        with col2:
            st.metric("Прогноз сбора", f"{prediction:,.0f} RUB")
        with col3:
            ratio = prediction / revenue if revenue > 0 else 0
            st.metric("Сбор/Выручка", f"{ratio:.1%}")
        
        # Дополнительная информация
        with st.expander("Подробности предсказания"):
            st.write(f"**Выбранный регион:** {selected_region} - {regions.get(selected_region, 'Неизвестно')}")
            st.write(f"**ОКОПФ:** {selected_okopf} - {okopf_types.get(selected_okopf, 'Неизвестно')}")
            st.write(f"**Количество признаков:** {len(features_df.columns)}")
            
            # Показываем важные признаки
            if hasattr(model, 'feature_importances_'):
                st.write("**Топ-5 важных признаков:**")
                importance_df = pd.DataFrame({
                    'Признак': ALL_FEATURE_NAMES,
                    'Важность': model.feature_importances_
                }).sort_values('Важность', ascending=False).head(5)
                st.dataframe(importance_df)
            
    except Exception as e:
        st.error(f"Произошла ошибка при расчете: {str(e)}")
        st.info("""
        Проверьте:
        1. Все ли поля формы заполнены
        2. Соответствует ли список признаков в ALL_FEATURE_NAMES вашей модели
        3. Порядок признаков должен быть ТОЧНО таким же как при обучении
        """)

# Информация в сайдбаре
with st.sidebar:
    st.header("ℹ️ Информация")
    st.write("Эта модель предсказывает потенциальный сбор средств для фонда на основе финансовых показателей.")
    st.write("**Инструкция:**")
    st.write("1. Заполните все поля формы")
    st.write("2. Нажмите 'Рассчитать прогноз'")
    st.write("3. Результат отобразится ниже")
    st.divider()
    st.write(f"**Модель использует:** {len(ALL_FEATURE_NAMES)} признаков")
    st.write(f"**Тип модели:** {type(model).__name__}")