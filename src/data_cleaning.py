import logging
from abc import ABC, abstractmethod
from typing import Union 
import zenml 
import pandas as pd 
from sklearn.model_selection import train_test_split
import numpy as np

## Abstract Class "Blueprint"
class DataStrategy(ABC):
    """
    Abstract Class Defining strategy for handling data
    """
    @abstractmethod
    def handle_data(self, data: pd.DataFrame) -> Union[pd.DataFrame, pd.Series]:
        pass
"""هذا يعني أن أي كلاس يرث من داتاستراتيجي يجب أن يطبق هذه الدالة، وإلا لن تستطيع إنشاء أوبجكت منه"""



class DataProcessStartegy(DataStrategy):
    """
    Strategy for preprocessing data
    """
    ## Override from abstract class
    def handle_data(self,data: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess data 
        """
        try:
            ## عملنا دروب عشان نبسط النموذج وما نعمل تنظيف للبيانات وهيك لاكن هاي الاعندة مهمة جدا
            data = data.drop(
                [
                    "order_approved_at",
                    "order_delivered_carrier_date",
                    "order_delivered_customer_date",
                    "order_estimated_delivery_date",
                    "order_purchase_timestamp",
                ],
                axis=1,
            )
            data["product_weight_g"].fillna(data["product_weight_g"].median(), inplace=True)
            data["product_length_cm"].fillna(data["product_length_cm"].median(), inplace=True)
            data["product_height_cm"].fillna(data["product_height_cm"].median(), inplace=True)
            data["product_width_cm"].fillna(data["product_width_cm"].median(), inplace=True)
            # write "No review" in review_comment_message column
            data["review_comment_message"].fillna("No review", inplace=True)

            data = data.select_dtypes(include=[np.number])
            cols_to_drop = ["customer_zip_code_prefix", "order_item_id"]
            data = data.drop(cols_to_drop, axis=1)

            return data
        
        except Exception as e:
            logging.error("Error in preprocessing data: {}".format(e))
            raise e 


class DataDivideStrategy(DataStrategy):
    """
    Strategy for divide data into train and test
    """
    ## Override from abstract class
    def handle_data(self, data: pd.DataFrame) -> Union[pd.DataFrame, pd.Series]:
        """
        Divide data int train and test
        X-train, X-tets --> DataFrame
        y_train, y_test --> Series
        """
        try:
            X = data.drop(["review_score"], axis=1)
            y = data["review_score"]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            return X_train, X_test, y_train, y_test

        except Exception as e:
            logging.error("Error in dividing data: {}".format(e))
            raise e


class DataCleaning:
    """
    Class for cleaning data which process the data and divides it into train and test
    """
    def __init__(self, data: pd.DataFrame, strategy: DataStrategy):## حطينا الستراتيجي الكلاس الاب عشان بس نعمل اوبجكت نقدر نحدد اي كلاس بدنا
        self.data = data 
        self.strategy = strategy
    
    def handle_data(self) -> Union[pd.DataFrame, pd.Series]:
        """
        Handle Data
        """
        try:
            return self.strategy.handle_data(self.data) ## حسب شو الاستراتيجية الي راح تنطلب بتم التنفيذ اما راح تكون تقسيم بيانات او معالجة بيانات
        except Exception as e:
            logging.error("Error in handling data {}".format(e))
            raise e 

""""هذه هي الفكرة الأساسية في Strategy Pattern.

بدلاً من أن نجعل كلاس الدتاكلين تعرف كيف تنظف البيانات وكيف تقسمها، نجعلها تستقبل الاستراتيجية المطلوبة وتنفذها."""
