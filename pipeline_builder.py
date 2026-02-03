from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from typing import Literal, Any, Dict

ProblemType = Literal["Classification", "Regression"]
ScalerName = Literal["None", "StandardScaler", "MinMaxScaler", "RobustScaler"]
SamplerName = Literal["None", "RandomOverSampler", "RandomUnderSampler", "SMOTE"]
ModelName = Literal["Logistic Regression", "RandomForestClassifier", "SVM", "Linear Regression", "RandomForestRegressor"]

def get_scaler(scaler_name: ScalerName) -> Any:
    """Retorna a instância do scaler scikit-learn selecionado."""
    if scaler_name == "StandardScaler":
        return StandardScaler()
    elif scaler_name == "MinMaxScaler":
        return MinMaxScaler()
    elif scaler_name == "RobustScaler":
        return RobustScaler()
    return "passthrough" # scikit-learn/imblearn pipeline aceita "passthrough" para pular a etapa

def get_sampler(sampler_name: SamplerName, random_state: int) -> Any:
    """Retorna a instância do sampler imbalanced-learn selecionado."""
    if sampler_name == "RandomOverSampler":
        return RandomOverSampler(random_state=random_state)
    elif sampler_name == "RandomUnderSampler":
        return RandomUnderSampler(random_state=random_state)
    elif sampler_name == "SMOTE":
        return SMOTE(random_state=random_state)
    return "passthrough"

def get_model(model_name: ModelName, random_state: int) -> Any:
    """Retorna a instância do modelo scikit-learn selecionado com seed fixa."""
    if model_name == "Logistic Regression":
        return LogisticRegression(random_state=random_state, max_iter=1000)
    elif model_name == "RandomForestClassifier":
        return RandomForestClassifier(random_state=random_state)
    elif model_name == "SVM":
        return SVC(random_state=random_state)
    elif model_name == "Linear Regression":
        return LinearRegression() # Regressão Linear não tem random_state
    elif model_name == "RandomForestRegressor":
        return RandomForestRegressor(random_state=random_state)
    raise ValueError(f"Modelo não suportado: {model_name}")

def build_pipeline(
    scaler_name: ScalerName, 
    sampler_name: SamplerName, 
    model_name: ModelName, 
    problem_type: ProblemType, 
    random_state: int
) -> ImbPipeline:
    """
    Constrói o pipeline de ML, garantindo que o sampler seja usado apenas para Classificação.
    """
    scaler = get_scaler(scaler_name)
    model = get_model(model_name, random_state)
    
    steps = [
        ('scaler', scaler),
    ]
    
    # O balanceamento é aplicado APENAS se for Classificação
    if problem_type == "Classification":
        sampler = get_sampler(sampler_name, random_state)
        steps.append(('sampler', sampler))
    elif sampler_name != "None":
        # Aviso metodológico: se o usuário escolheu um sampler para Regressão, ele será ignorado
        # A UI deve impedir isso, mas o backend garante a corretude.
        print(f"Aviso: Sampler '{sampler_name}' ignorado para problema de Regressão.")
    
    steps.append(('model', model))
    
    # Usa ImbPipeline para suportar samplers
    return ImbPipeline(steps)

# Mapeamento de modelos por tipo de problema para uso na UI
MODEL_MAP: Dict[ProblemType, list[ModelName]] = {
    "Classification": ["Logistic Regression", "RandomForestClassifier", "SVM"],
    "Regression": ["Linear Regression", "RandomForestRegressor"]
}

SCALER_OPTIONS: list[ScalerName] = ["None", "StandardScaler", "MinMaxScaler", "RobustScaler"]
SAMPLER_OPTIONS: list[SamplerName] = ["None", "RandomOverSampler", "RandomUnderSampler", "SMOTE"]
