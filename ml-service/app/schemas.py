from pydantic import BaseModel
from typing import Dict, Any, Optional, List


class PredictRequest(BaseModel):
    customer_id: Optional[str] = None
    features: Dict[str, Any]


class Factor(BaseModel):
    feature: str
    shap_value: float
    direction: str
    value: Any


class PredictResponse(BaseModel):
    customer_id: Optional[str]
    raw_probability: Optional[float]
    calibrated_probability: Optional[float]
    threshold: float
    prediction: int
    risk_level: str
    model_version: Optional[str]
    explanation: Optional[Dict[str, List[Factor]]]
