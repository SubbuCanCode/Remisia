"""
Pydantic schemas for KAIROS API

Defines request and response models for all API endpoints.
"""

from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field, validator
from datetime import datetime
from enum import Enum


class CancerSubtype(str, Enum):
    """Cancer subtype enumeration"""
    BRCA = "BRCA"
    LUAD = "LUAD"
    COAD = "COAD"
    PRAD = "PRAD"
    SKCM = "SKCM"
    GBM = "GBM"
    OV = "OV"
    KIRC = "KIRC"


class Sex(str, Enum):
    """Sex enumeration"""
    MALE = "male"
    FEMALE = "female"
    M = "M"
    F = "F"


class CancerStage(str, Enum):
    """Cancer stage enumeration"""
    I = "I"
    IA = "IA"
    IB = "IB"
    II = "II"
    IIA = "IIA"
    IIB = "IIB"
    III = "III"
    IIIA = "IIIA"
    IIIB = "IIIB"
    IIIC = "IIIC"
    IV = "IV"


class PatientClinicalData(BaseModel):
    """Patient clinical data schema"""
    age: int = Field(..., ge=0, le=120, description="Patient age in years")
    sex: Sex = Field(..., description="Patient sex")
    stage: CancerStage = Field(..., description="Cancer stage")
    ecog_score: int = Field(0, ge=0, le=4, description="ECOG performance status")
    tumor_size: Optional[float] = Field(None, ge=0, le=50, description="Tumor size in cm")
    lymph_nodes: Optional[int] = Field(0, ge=0, le=50, description="Number of positive lymph nodes")
    metastatic_sites: Optional[int] = Field(0, ge=0, le=10, description="Number of metastatic sites")
    performance_status: Optional[float] = Field(1.0, ge=0, le=100, description="Performance status (KPS)")
    weight_loss: Optional[float] = Field(0, ge=0, le=50, description="Weight loss percentage")
    comorbidities: Optional[int] = Field(0, ge=0, le=10, description="Number of comorbidities")
    family_history: Optional[int] = Field(0, ge=0, le=1, description="Family history (0=no, 1=yes)")
    smoking_status: Optional[int] = Field(0, ge=0, le=2, description="Smoking status (0=never, 1=former, 2=current)")


class LaboratoryData(BaseModel):
    """Laboratory data schema"""
    hemoglobin: Optional[float] = Field(12.0, ge=0, le=20, description="Hemoglobin (g/dL)")
    white_blood_count: Optional[float] = Field(7.0, ge=0, le=100, description="White blood count (x10^9/L)")
    platelet_count: Optional[float] = Field(250.0, ge=0, le=1000, description="Platelet count (x10^9/L)")
    creatinine: Optional[float] = Field(1.0, ge=0, le=10, description="Creatinine (mg/dL)")


class GenomicData(BaseModel):
    """Genomic data schema"""
    mutations: Optional[Dict[str, str]] = Field(default_factory=dict, description="Gene mutations (gene -> status)")
    cnv: Optional[Dict[str, float]] = Field(default_factory=dict, description="Copy number variations")
    pathway_scores: Optional[Dict[str, float]] = Field(default_factory=dict, description="Pathway activity scores")
    
    @validator('mutations')
    def validate_mutations(cls, v):
        if v:
            for gene, status in v.items():
                if status not in ['mutated', 'wild-type', 'wt', 'mut', 'WT']:
                    raise ValueError(f"Invalid mutation status for {gene}: {status}")
        return v


class TreatmentHistory(BaseModel):
    """Treatment history schema"""
    prior_therapy: List[str] = Field(default_factory=list, description="List of prior therapies")
    prior_responses: Optional[List[str]] = Field(None, description="Response to prior therapies")
    prior_toxicities: Optional[List[str]] = Field(None, description="Toxicities from prior therapies")


class PatientData(BaseModel):
    """Complete patient data schema"""
    clinical: PatientClinicalData
    laboratory: Optional[LaboratoryData] = Field(default_factory=LaboratoryData)
    genomic: Optional[GenomicData] = Field(default_factory=GenomicData)
    treatment_history: Optional[TreatmentHistory] = Field(default_factory=TreatmentHistory)
    
    class Config:
        json_schema_extra = {
            "example": {
                "clinical": {
                    "age": 65,
                    "sex": "male",
                    "stage": "III",
                    "ecog_score": 1,
                    "tumor_size": 4.5,
                    "lymph_nodes": 2,
                    "metastatic_sites": 0
                },
                "laboratory": {
                    "hemoglobin": 13.5,
                    "white_blood_count": 8.2,
                    "platelet_count": 280,
                    "creatinine": 1.1
                },
                "genomic": {
                    "mutations": {
                        "TP53": "mutated",
                        "KRAS": "wild-type",
                        "EGFR": "wild-type"
                    },
                    "cnv": {
                        "MYC": 2.5,
                        "CDKN2A": -1.5
                    },
                    "pathway_scores": {
                        "HALLMARK_P53_PATHWAY": 0.8,
                        "HALLMARK_DNA_REPAIR": -0.3
                    }
                },
                "treatment_history": {
                    "prior_therapy": ["Surgery", "Radiation"],
                    "prior_responses": ["Complete response", "Partial response"]
                }
            }
        }


# Response Schemas

class BasePredictionResponse(BaseModel):
    """Base prediction response schema"""
    prediction: Any = Field(..., description="Primary prediction result")
    confidence: float = Field(..., ge=0, le=1, description="Model confidence score")
    features: List[str] = Field(..., description="Top contributing features")
    feature_importance: Dict[str, float] = Field(..., description="Feature importance scores")
    caveats: List[str] = Field(..., description="Prediction caveats and warnings")
    next_steps: List[str] = Field(..., description="Recommended next steps")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Prediction timestamp")


class SurvivalPredictionResponse(BasePredictionResponse):
    """Survival analysis response schema"""
    log_hazard_ratio: float = Field(..., description="Log hazard ratio")
    risk_group: str = Field(..., description="Risk group (low/medium/high)")
    c_index: float = Field(..., ge=0, le=1, description="Model C-index")
    km_interpretation: str = Field(..., description="Kaplan-Meier curve interpretation")


class SubtypePredictionResponse(BasePredictionResponse):
    """Cancer subtype detection response schema"""
    predicted_subtype: CancerSubtype = Field(..., description="Predicted cancer subtype")
    probability_distribution: Dict[str, float] = Field(..., description="Probability distribution across subtypes")
    top_3_subtypes: List[tuple] = Field(..., description="Top 3 subtypes with probabilities")
    uncertainty_flag: bool = Field(..., description="Whether classification is uncertain")


class DrugResponseResponse(BasePredictionResponse):
    """Drug response prediction response schema"""
    ic50_predictions: Dict[str, float] = Field(..., description="IC50 predictions for all drugs")
    ranked_drugs: List[tuple] = Field(..., description="Drugs ranked by sensitivity")
    molecular_rationale: str = Field(..., description="Molecular rationale for predictions")
    top_drug: str = Field(..., description="Most sensitive drug")
    top_drug_ic50: float = Field(..., description="IC50 for most sensitive drug")


class TreatmentRecommendationResponse(BasePredictionResponse):
    """Treatment recommendation response schema"""
    ranked_treatments: List[tuple] = Field(..., description="Treatments ranked by Q-value")
    q_values: Dict[str, float] = Field(..., description="Q-values for all treatments")
    clinical_rationale: str = Field(..., description="Clinical rationale for recommendations")
    top_treatment: str = Field(..., description="Top recommended treatment")
    top_q_value: float = Field(..., description="Q-value for top treatment")


class ComprehensiveAnalysisResponse(BaseModel):
    """Comprehensive analysis response combining all predictions"""
    patient_id: Optional[str] = Field(None, description="Patient identifier (if provided)")
    survival: SurvivalPredictionResponse = Field(..., description="Survival analysis result")
    subtype: SubtypePredictionResponse = Field(..., description="Subtype detection result")
    drug_response: DrugResponseResponse = Field(..., description="Drug response prediction result")
    treatment: TreatmentRecommendationResponse = Field(..., description="Treatment recommendation result")
    overall_confidence: float = Field(..., ge=0, le=1, description="Overall confidence across all predictions")
    summary: str = Field(..., description="Clinical summary of all predictions")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Analysis timestamp")


# Request Schemas for Batch Processing

class BatchPatientData(BaseModel):
    """Batch patient data schema"""
    patients: List[PatientData] = Field(..., description="List of patient data")
    analysis_types: List[str] = Field(default=["survival", "subtype", "drug_response", "treatment"], 
                                     description="Types of analysis to perform")


class BatchAnalysisResponse(BaseModel):
    """Batch analysis response schema"""
    results: List[ComprehensiveAnalysisResponse] = Field(..., description="Analysis results for each patient")
    summary: Dict[str, Any] = Field(..., description="Batch summary statistics")
    processing_time: float = Field(..., description="Total processing time in seconds")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Batch timestamp")


# Model Management Schemas

class ModelInfo(BaseModel):
    """Model information schema"""
    name: str = Field(..., description="Model name")
    version: str = Field(..., description="Model version")
    type: str = Field(..., description="Model type")
    performance_metrics: Dict[str, float] = Field(..., description="Performance metrics")
    last_updated: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Last update timestamp")
    is_trained: bool = Field(..., description="Whether model is trained")
    training_data_size: Optional[int] = Field(None, description="Training dataset size")


class ModelListResponse(BaseModel):
    """Model list response schema"""
    models: List[ModelInfo] = Field(..., description="List of available models")
    total_count: int = Field(..., description="Total number of models")


class TrainingRequest(BaseModel):
    """Model training request schema"""
    model_type: str = Field(..., description="Type of model to train")
    training_data_path: str = Field(..., description="Path to training data")
    hyperparameters: Optional[Dict[str, Any]] = Field(None, description="Training hyperparameters")
    validation_split: float = Field(0.2, ge=0, le=0.5, description="Validation split ratio")


class TrainingResponse(BaseModel):
    """Model training response schema"""
    model_id: str = Field(..., description="Model ID")
    training_status: str = Field(..., description="Training status")
    training_history: Dict[str, List[float]] = Field(..., description="Training history")
    final_metrics: Dict[str, float] = Field(..., description="Final performance metrics")
    training_time: float = Field(..., description="Training time in seconds")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Training timestamp")


# Health and Status Schemas

class HealthResponse(BaseModel):
    """Health check response schema"""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    uptime: float = Field(..., description="Service uptime in seconds")
    models_loaded: int = Field(..., description="Number of loaded models")
    memory_usage: float = Field(..., description="Memory usage in MB")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Health check timestamp")


class ErrorResponse(BaseModel):
    """Error response schema"""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Error details")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Error timestamp")


# Validation Schemas

class DataValidationResponse(BaseModel):
    """Data validation response schema"""
    is_valid: bool = Field(..., description="Whether data is valid")
    errors: List[str] = Field(default_factory=list, description="Validation errors")
    warnings: List[str] = Field(default_factory=list, description="Validation warnings")
    phi_detected: bool = Field(..., description="Whether PHI was detected")
    completeness_score: float = Field(..., ge=0, le=1, description="Data completeness score")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Validation timestamp")


# Utility Schemas

class FeatureImportanceResponse(BaseModel):
    """Feature importance response schema"""
    feature_importance: Dict[str, float] = Field(..., description="Feature importance scores")
    top_features: List[str] = Field(..., description="Top contributing features")
    explanation_method: str = Field(..., description="Method used for explanation")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Explanation timestamp")


class ModelExplanationResponse(BaseModel):
    """Model explanation response schema"""
    prediction_id: str = Field(..., description="Prediction identifier")
    explanations: Dict[str, Any] = Field(..., description="Model explanations")
    shap_values: Optional[List[float]] = Field(None, description="SHAP values")
    lime_explanation: Optional[Dict[str, Any]] = Field(None, description="LIME explanation")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="Explanation timestamp")
