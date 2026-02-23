import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    mean_squared_error, mean_absolute_error, roc_auc_score, average_precision_score,r2_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve
)
from imblearn.pipeline import Pipeline as ImbPipeline
from typing import Dict, Any, List, Tuple
import numpy as np
import joblib
import io

def evaluate_model(
    pipeline: ImbPipeline, 
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    X_test: pd.DataFrame, 
    y_test: pd.Series, 
    problem_type: str
) -> Dict[str, Any]:
    """
    Treina o pipeline no conjunto de treino e avalia no conjunto de teste intocado.
    Retorna um dicionário com as métricas de avaliação e o objeto do pipeline treinado.
    """
    
    # 1. Treinamento (fit)
    pipeline.fit(X_train, y_train)
    
    # 2. Predição
    y_pred = pipeline.predict(X_test)
    
    metrics = {}
    y_score = None
    
    if problem_type == "Classification":
        metrics["accuracy"] = accuracy_score(y_test, y_pred)
        average_type = 'weighted' if y_test.nunique() > 2 else 'binary'
        metrics["precision"] = precision_score(y_test, y_pred, average=average_type, zero_division=0)
        metrics["recall"] = recall_score(y_test, y_pred, average=average_type, zero_division=0)
        metrics["f1_score"] = f1_score(y_test, y_pred, average=average_type, zero_division=0)
        
        # Probabilidades para curvas ROC e PR (se o modelo suportar)
        if hasattr(pipeline, "predict_proba"):
            y_score = pipeline.predict_proba(X_test)
        
    elif problem_type == "Regression":
        metrics["rmse"] = np.sqrt(mean_squared_error(y_test, y_pred))
        metrics["mae"] = mean_absolute_error(y_test, y_pred)
        metrics["r2_score"] = r2_score(y_test, y_pred)
        
    return {
        "metrics": metrics,
        "pipeline": pipeline,
        "y_pred": y_pred,
        "y_score": y_score
    }

def generate_plots(
    y_test: pd.Series, 
    y_pred: np.ndarray, 
    y_score: np.ndarray = None, 
    problem_type: str = "Classification"
) -> List[plt.Figure]:

    figures = []

    if problem_type == "Classification":

        # 1. Matriz de Confusão
        fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
        ax_cm.set_title('Matriz de Confusão')
        ax_cm.set_xlabel('Predito')
        ax_cm.set_ylabel('Real')

        figures.append(fig_cm)

        if y_score is not None and len(np.unique(y_test)) == 2:

            # 2. Curva ROC
            fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
            fpr, tpr, _ = roc_curve(y_test, y_score[:, 1])
            roc_auc = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, lw=2)
            ax_roc.set_title('Curva ROC')
            ax_roc.set_xlabel('False Positive Rate')
            ax_roc.set_ylabel('True Positive Rate')

            figures.append(fig_roc)

            # 3. Curva PR
            fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
            precision, recall, _ = precision_recall_curve(y_test, y_score[:, 1])
            ax_pr.plot(recall, precision, lw=2)
            ax_pr.set_title('Curva Precision-Recall')
            ax_pr.set_xlabel('Recall')
            ax_pr.set_ylabel('Precision')

            figures.append(fig_pr)

    return figures

def save_pipeline_to_buffer(pipeline: ImbPipeline) -> io.BytesIO:
    """Serializa o pipeline para um buffer de bytes para download."""
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    buffer.seek(0)
    return buffer

def run_lstm_experiment(
    model_fn,
    X_train,
    y_train,
    X_test,
    y_test,
    epochs=20,
    batch_size=32
):
    model = model_fn(input_shape=X_train.shape[1:])

    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=1
    )

    y_prob = model.predict(X_test).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "auprc": average_precision_score(y_test, y_prob)
    }

    return {
        "model": model,
        "metrics": metrics,
        "y_pred": y_pred,
        "y_score": np.column_stack([1 - y_prob, y_prob])
    }