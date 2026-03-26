import joblib
import pandas as pd



model = joblib.load('house_model.pkl')
scaler = joblib.load('scaler.pkl')


feature_columns = [
    'housing_median_age',
    'total_rooms',
    'total_bedrooms',
    'median_income',
    'ocean_proximity_INLAND',
    'ocean_proximity_ISLAND',
    'ocean_proximity_NEAR BAY',
    'ocean_proximity_NEAR OCEAN'
]

def get_input():
    try:
        print("\nВведите данные:")

        age = float(input("Housing median age: "))
        rooms = float(input("Total rooms: "))
        bedrooms = float(input("Total bedrooms: "))
        income = float(input("Median income от 1 до 5: "))
        ocean = input("Ocean proximity (INLAND / ISLAND / NEAR BAY / NEAR OCEAN): ").upper()

        data = dict.fromkeys(feature_columns, 0)

        data['housing_median_age'] = age
        data['total_rooms'] = rooms
        data['total_bedrooms'] = bedrooms
        data['median_income'] = income

        col = f"ocean_proximity_{ocean}"
        if col in data:
            data[col] = 1
        else:
            print(" Неверная категория!")
            return None

        return pd.DataFrame([data])

    except ValueError:
        print(" Нужно вводить числа!")
        return None


while True:
    user_data = get_input()

    if user_data is not None:
        user_scaled = scaler.transform(user_data)
        prediction = model.predict(user_scaled)

        print(f" Цена дома: {prediction[0]:.2f}")

    again = input("Еще раз? (y/n): ")
    if again != 'y':
        break