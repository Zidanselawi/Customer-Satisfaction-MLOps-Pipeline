from fastapi import FastAPI
from deployment.model_loader import load_model
import pandas as pd
from pydantic import BaseModel

## uvicorn deployment.main:app --reload

class CustomerData(BaseModel):
    payment_sequential: int
    payment_installments: int
    payment_value: float
    price: float
    freight_value: float
    product_name_lenght: float
    product_description_lenght: float
    product_photos_qty: float
    product_weight_g: float
    product_length_cm: float
    product_height_cm: float
    product_width_cm: float

# Create FastAPI application
app = FastAPI(title="Customer Satisfaction Prediction API")

# Load model once when the application starts
model = load_model()


@app.get("/")
def home():
    return {"message": "Customer Satisfaction API is running"}

"""
- GET: نطلب معلومات من السيرفر.
- POST: نرسل بيانات إلى السيرفر ليعالجه
"""

@app.post("/predict")
def predict(data: CustomerData):

    input_data = pd.DataFrame([data.model_dump()]) ## model_dump() ترجع Python Dictionary

    input_data = input_data[model.feature_names_in_]
    """
    - model.feature_names_in_: ترجع أسماء الأعمدة التي تم تدريب النموذج عليها"""

    prediction = model.predict(input_data)

    predicted_score = float(prediction[0].item())

    return {
        "predicted_review_score": predicted_score
    }

""""
Client

يرسل بيانات العميل

FastAPI – POST /predict

استقبال البيانات والتحقق منها عبر Pydantic

Preprocessing

Dictionary → DataFrame → Feature Ordering

Trained Model

model.predict(input_data)

JSON Response

predicted_review_score: 4.
"""