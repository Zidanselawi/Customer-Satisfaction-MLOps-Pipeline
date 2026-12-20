from deployment.model_loader import load_model

model = load_model()

import pandas as pd

input_data = pd.DataFrame([{
    "payment_sequential": 1,
    "payment_installments": 2,
    "payment_value": 100.0,
    "price": 80.0,
    "freight_value": 20.0,
    "product_name_lenght": 40,
    "product_description_lenght": 200,
    "product_photos_qty": 3,
    "product_weight_g": 500,
    "product_length_cm": 20,
    "product_height_cm": 10,
    "product_width_cm": 15
}])

# Ensure the exact training feature order
input_data = input_data[model.feature_names_in_]

prediction = model.predict(input_data)

print("Predicted Review Score:", prediction[0])