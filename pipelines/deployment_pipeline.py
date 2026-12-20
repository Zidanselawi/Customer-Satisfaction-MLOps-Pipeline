import numpy as np 
import pandas as pd
from zenml import pipeline, step
from zenml.config import DockerSettings
from zenml.constants import DEFAULT_SERVICE_START_STOP_TIMEOUT
from zenml.integrations.constants import MLFLOW
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import MLFlowModelDeployer
from zenml.integrations.mlflow.services import MLFlowDeploymentService
from zenml.integrations.mlflow.steps import mlflow_model_deployer_step
from pydantic import BaseModel

from steps.clean_data import clean_df
from steps.evaluation import evaluate_model
from steps.ingest_data import ingest_df
from steps.model_train import train_model
from steps.config import ModelNameConfig

docker_settings = DockerSettings(required_integrations=[MLFLOW]) ## هنا أنت تخبر زين ام ال أن الـ بايبلابن يحتاج إلى مل ال فلو انتيجراشن داخل بيئة دوكر

## Class Attribute
class DeploymentTriggerConfig(BaseModel):
    """Deployment Trigger"""

    min_accuracy: float = 0.0
    
@step
def deployment_trigger(
    accuracy: float,
    config: DeploymentTriggerConfig,
):
    """Implements a simple model deployment trigger that looks at the input model accuracy and decided if it is good enough to deploy or not"""
    return accuracy > config.min_accuracy ## TRUE if and only if r2_score >= 0.0


@pipeline(enable_cache=False, settings={"docker":docker_settings}) ## diff between this pipeline and pipelines.training_pipeline.py  is Using --> mlflow_model_deployer_step
def continuous_deployment_pipeline(
    data_path: str, 
    min_accuracy: float = 0,
    workers: int = 1,
    timeout: int = DEFAULT_SERVICE_START_STOP_TIMEOUT):

    df = ingest_df(data_path=data_path)
    X_train, X_test, y_train, y_test = clean_df(df)
    config = ModelNameConfig(
            model_name="LinearRegression")
    model = train_model(X_train, X_test, y_train, y_test,config)
    r2_score, mse = evaluate_model(model, X_test, y_test)

    config = DeploymentTriggerConfig(
    min_accuracy=min_accuracy)
   
    deployment_decision = deployment_trigger(r2_score,config) ## اتخاذ قرار: هل دقة النموذج تسمح بنشره؟  --> step like any step before
    mlflow_model_deployer_step(
        model=model,
        deploy_decision=deployment_decision,
        workers=workers,
        timeout=timeout,) ## نشر النموذج إذا اجتاز شرط التقييم