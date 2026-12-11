
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="house_price_prediction_pipeline",
    description="Train house price models and select the best model",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["machine-learning", "house-price"],
) as dag:

    train_model = BashOperator(
        task_id="train_model",
        bash_command="cd /opt/airflow/project && python src/train_model.py",
    )

    select_best_model = BashOperator(
        task_id="select_best_model",
        bash_command="cd /opt/airflow/project && python src/select_best_model.py",
    )

    train_model >> select_best_model
