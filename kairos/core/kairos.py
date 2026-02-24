"""
KAIROS - Cancer Intelligence Platform
Clinical AI Assistant for Oncology

This is the main Kairos class that orchestrates all cancer intelligence capabilities.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .config import config
from ..models.survival.deepsurv import DeepSurvModel
from ..models.subtype.classifier import CancerSubtypeClassifier
from ..models.drug_response.predictor import DrugResponsePredictor
from ..models.treatment.recommender import TreatmentRecommender
from ..utils.explainability import Explainer


@dataclass
class PredictionResult:
    """Base class for all prediction results"""
    prediction: Any
    confidence: float
    features: List[str]
    feature_importance: Dict[str, float]
    caveats: List[str]
    next_steps: List[str]


@dataclass
class SurvivalResult(PredictionResult):
    """Survival analysis result"""
    log_hazard_ratio: float
    risk_group: str
    c_index: float
    km_interpretation: str


@dataclass
class SubtypeResult(PredictionResult):
    """Cancer subtype detection result"""
    predicted_subtype: str
    probability_distribution: Dict[str, float]
    top_3_subtypes: List[Tuple[str, float]]


@dataclass
class DrugResponseResult(PredictionResult):
    """Drug response prediction result"""
    ic50_predictions: Dict[str, float]
    ranked_drugs: List[Tuple[str, float]]
    molecular_rationale: str


@dataclass
class TreatmentResult(PredictionResult):
    """Treatment recommendation result"""
    ranked_treatments: List[Tuple[str, float]]
    q_values: Dict[str, float]
    clinical_rationale: str


class Kairos:
    """
    KAIROS - Clinical AI Assistant for Oncology
    
    You are Kairos, an advanced clinical AI assistant built to support oncologists 
    and cancer researchers in understanding, predicting, and managing cancer outcomes.
    
    Core Capabilities:
    1. Survival & Prognosis Analysis (DeepSurv)
    2. Cancer Subtype Detection & Early Detection
    3. Drug Response Prediction
    4. Treatment Recommendation
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """Initialize Kairos with all models"""
        self.logger = logging.getLogger(__name__)
        self.model_path = model_path or config.MODEL_PATH
        
        # Initialize all models
        self._initialize_models()
        
        # Initialize explainer
        self.explainer = Explainer()
        
        self.logger.info("KAIROS initialized successfully")
    
    def _initialize_models(self):
        """Initialize all ML models"""
        try:
            self.survival_model = DeepSurvModel(
                model_path=f"{self.model_path}/survival/deepsurv.pt",
                device=config.DEVICE
            )
            
            self.subtype_classifier = CancerSubtypeClassifier(
                model_path=f"{self.model_path}/subtype/classifier.pt",
                device=config.DEVICE
            )
            
            self.drug_response_predictor = DrugResponsePredictor(
                model_path=f"{self.model_path}/drug_response/predictor.pt",
                device=config.DEVICE
            )
            
            self.treatment_recommender = TreatmentRecommender(
                model_path=f"{self.model_path}/treatment/recommender.pt",
                device=config.DEVICE
            )
            
        except Exception as e:
            self.logger.error(f"Failed to initialize models: {e}")
            raise
    
    def analyze_survival(self, patient_data: Dict[str, Any]) -> SurvivalResult:
        """
        Analyze patient survival likelihood using DeepSurv model
        
        Args:
            patient_data: Dictionary containing patient genomic and clinical features
            
        Returns:
            SurvivalResult with log-hazard ratio, risk group, and interpretation
        """
        self.logger.info("Starting survival analysis")
        
        # Validate input data
        validation_issues = self._validate_survival_input(patient_data)
        
        # Make prediction
        prediction_data = self.survival_model.predict(patient_data)
        
        # Extract key metrics
        log_hazard_ratio = prediction_data["log_hazard_ratio"]
        risk_group = self._determine_risk_group(log_hazard_ratio)
        c_index = prediction_data["c_index"]
        
        # Generate explanation
        explanation = self.explainer.explain_survival(
            patient_data, prediction_data, self.survival_model
        )
        
        # Generate clinical interpretation
        km_interpretation = self._generate_km_interpretation(
            log_hazard_ratio, risk_group, c_index
        )
        
        # Create caveats and next steps
        caveats = self._generate_survival_caveats(patient_data, validation_issues)
        next_steps = self._generate_survival_next_steps(patient_data, prediction_data)
        
        return SurvivalResult(
            prediction=log_hazard_ratio,
            confidence=prediction_data["confidence"],
            features=explanation["top_features"],
            feature_importance=explanation["feature_importance"],
            caveats=caveats,
            next_steps=next_steps,
            log_hazard_ratio=log_hazard_ratio,
            risk_group=risk_group,
            c_index=c_index,
            km_interpretation=km_interpretation
        )
    
    def detect_subtype(self, patient_data: Dict[str, Any]) -> SubtypeResult:
        """
        Classify tumor type using multimodal signals
        
        Args:
            patient_data: Dictionary containing mutations, CNV, RNA scores, and clinical data
            
        Returns:
            SubtypeResult with predicted cancer subtype and probability distribution
        """
        self.logger.info("Starting cancer subtype detection")
        
        # Validate input data
        validation_issues = self._validate_subtype_input(patient_data)
        
        # Make prediction
        prediction_data = self.subtype_classifier.predict(patient_data)
        
        # Extract top predictions
        probability_distribution = prediction_data["probabilities"]
        top_3_subtypes = self._get_top_subtypes(probability_distribution, 3)
        predicted_subtype = top_3_subtypes[0][0]
        
        # Check for uncertainty
        is_uncertain = self._check_classification_uncertainty(top_3_subtypes)
        
        # Generate explanation
        explanation = self.explainer.explain_subtype(
            patient_data, prediction_data, self.subtype_classifier
        )
        
        # Create caveats and next steps
        caveats = self._generate_subtype_caveats(patient_data, validation_issues, is_uncertain)
        next_steps = self._generate_subtype_next_steps(patient_data, prediction_data, is_uncertain)
        
        return SubtypeResult(
            prediction=predicted_subtype,
            confidence=prediction_data["confidence"],
            features=explanation["top_features"],
            feature_importance=explanation["feature_importance"],
            caveats=caveats,
            next_steps=next_steps,
            predicted_subtype=predicted_subtype,
            probability_distribution=probability_distribution,
            top_3_subtypes=top_3_subtypes
        )
    
    def predict_drug_response(self, patient_data: Dict[str, Any]) -> DrugResponseResult:
        """
        Predict tumor response to specific drugs based on molecular profile
        
        Args:
            patient_data: Dictionary containing molecular profile and clinical data
            
        Returns:
            DrugResponseResult with IC50 predictions and ranked drug list
        """
        self.logger.info("Starting drug response prediction")
        
        # Validate input data
        validation_issues = self._validate_drug_input(patient_data)
        
        # Make predictions
        prediction_data = self.drug_response_predictor.predict(patient_data)
        
        # Extract drug predictions
        ic50_predictions = prediction_data["ic50_values"]
        ranked_drugs = self._rank_drugs_by_ic50(ic50_predictions)
        
        # Generate molecular rationale
        molecular_rationale = self._generate_molecular_rationale(
            patient_data, prediction_data
        )
        
        # Generate explanation
        explanation = self.explainer.explain_drug_response(
            patient_data, prediction_data, self.drug_response_predictor
        )
        
        # Create caveats and next steps
        caveats = self._generate_drug_caveats(patient_data, validation_issues)
        next_steps = self._generate_drug_next_steps(patient_data, prediction_data)
        
        return DrugResponseResult(
            prediction=ranked_drugs[0][0],  # Top drug
            confidence=prediction_data["confidence"],
            features=explanation["top_features"],
            feature_importance=explanation["feature_importance"],
            caveats=caveats,
            next_steps=next_steps,
            ic50_predictions=ic50_predictions,
            ranked_drugs=ranked_drugs,
            molecular_rationale=molecular_rationale
        )
    
    def recommend_treatment(self, patient_data: Dict[str, Any]) -> TreatmentResult:
        """
        Recommend treatment protocols using Conservative Q-Learning
        
        Args:
            patient_data: Dictionary containing patient profile and treatment history
            
        Returns:
            TreatmentResult with ranked treatments and Q-values
        """
        self.logger.info("Starting treatment recommendation")
        
        # Validate input data
        validation_issues = self._validate_treatment_input(patient_data)
        
        # Make recommendations
        prediction_data = self.treatment_recommender.predict(patient_data)
        
        # Extract treatment rankings
        ranked_treatments = prediction_data["ranked_treatments"]
        q_values = prediction_data["q_values"]
        
        # Generate clinical rationale
        clinical_rationale = self._generate_clinical_rationale(
            patient_data, prediction_data
        )
        
        # Generate explanation
        explanation = self.explainer.explain_treatment(
            patient_data, prediction_data, self.treatment_recommender
        )
        
        # Create caveats and next steps
        caveats = self._generate_treatment_caveats(patient_data, validation_issues)
        next_steps = self._generate_treatment_next_steps(patient_data, prediction_data)
        
        return TreatmentResult(
            prediction=ranked_treatments[0][0],  # Top treatment
            confidence=prediction_data["confidence"],
            features=explanation["top_features"],
            feature_importance=explanation["feature_importance"],
            caveats=caveats,
            next_steps=next_steps,
            ranked_treatments=ranked_treatments,
            q_values=q_values,
            clinical_rationale=clinical_rationale
        )
    
    def format_response(self, result: PredictionResult, analysis_type: str) -> str:
        """
        Format prediction result according to KAIROS response structure
        
        Args:
            result: Prediction result object
            analysis_type: Type of analysis (survival, subtype, drug, treatment)
            
        Returns:
            Formatted response string
        """
        response = []
        
        # Prediction section
        response.append(f"**[{analysis_type.upper()} PREDICTION]**")
        response.append(f"{self._format_prediction(result, analysis_type)}")
        response.append("")
        
        # Confidence section
        response.append("**[CONFIDENCE]**")
        response.append(f"Model confidence: {result.confidence:.2f}")
        response.append(f"Key driving features: {', '.join(result.features[:3])}")
        response.append("")
        
        # Clinical rationale section
        response.append("**[CLINICAL RATIONALE]**")
        response.append(self._format_clinical_rationale(result, analysis_type))
        response.append("")
        
        # Caveats section
        response.append("**[CAVEATS & FLAGS]**")
        for caveat in result.caveats:
            response.append(f"- {caveat}")
        response.append("")
        
        # Next steps section
        response.append("**[RECOMMENDED NEXT STEPS]**")
        for step in result.next_steps:
            response.append(f"{step}")
        
        return "\n".join(response)
    
    # Private helper methods
    def _validate_survival_input(self, patient_data: Dict) -> List[str]:
        """Validate survival analysis input data"""
        issues = []
        required_features = ["age", "sex", "stage", "ecog_score"]
        
        for feature in required_features:
            if feature not in patient_data:
                issues.append(f"Missing required feature: {feature}")
        
        # Check data quality
        if self._calculate_missing_ratio(patient_data) > config.MISSING_DATA_THRESHOLD:
            issues.append("High missing data ratio may affect prediction quality")
        
        return issues
    
    def _validate_subtype_input(self, patient_data: Dict) -> List[str]:
        """Validate subtype detection input data"""
        issues = []
        
        # Check for genomic data
        if "mutations" not in patient_data and "cnv" not in patient_data:
            issues.append("No genomic data available - classification may be unreliable")
        
        return issues
    
    def _validate_drug_input(self, patient_data: Dict) -> List[str]:
        """Validate drug response prediction input data"""
        issues = []
        
        # Check for molecular profile
        if "mutations" not in patient_data:
            issues.append("Missing mutation data - drug response predictions may be less accurate")
        
        return issues
    
    def _validate_treatment_input(self, patient_data: Dict) -> List[str]:
        """Validate treatment recommendation input data"""
        issues = []
        
        # Check for clinical staging
        if "stage" not in patient_data:
            issues.append("Missing cancer stage - treatment recommendations may be suboptimal")
        
        return issues
    
    def _determine_risk_group(self, log_hazard_ratio: float) -> str:
        """Determine risk group from log hazard ratio"""
        if log_hazard_ratio > 0.5:
            return "high"
        elif log_hazard_ratio < -0.5:
            return "low"
        else:
            return "medium"
    
    def _generate_km_interpretation(self, log_hr: float, risk_group: str, c_index: float) -> str:
        """Generate Kaplan-Meier curve interpretation"""
        if risk_group == "high":
            return (f"This patient's profile suggests elevated mortality risk compared to cohort median. "
                   f"Log-hazard ratio of {log_hr:.2f} indicates worse survival probability. "
                   f"C-index of {c_index:.2f} indicates {'good' if c_index > 0.7 else 'moderate'} model performance.")
        elif risk_group == "low":
            return (f"This patient's profile suggests favorable survival prospects. "
                   f"Log-hazard ratio of {log_hr:.2f} indicates better survival probability. "
                   f"C-index of {c_index:.2f} indicates {'good' if c_index > 0.7 else 'moderate'} model performance.")
        else:
            return (f"This patient's profile suggests intermediate survival risk. "
                   f"Log-hazard ratio of {log_hr:.2f} indicates average survival probability. "
                   f"C-index of {c_index:.2f} indicates {'good' if c_index > 0.7 else 'moderate'} model performance.")
    
    def _get_top_subtypes(self, probabilities: Dict[str, float], n: int) -> List[Tuple[str, float]]:
        """Get top N subtypes by probability"""
        sorted_subtypes = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        return sorted_subtypes[:n]
    
    def _check_classification_uncertainty(self, top_subtypes: List[Tuple[str, float]]) -> bool:
        """Check if classification is uncertain"""
        if len(top_subtypes) < 2:
            return False
        
        margin = top_subtypes[0][1] - top_subtypes[1][1]
        return margin < config.UNCERTAINTY_MARGIN
    
    def _rank_drugs_by_ic50(self, ic50_predictions: Dict[str, float]) -> List[Tuple[str, float]]:
        """Rank drugs by IC50 (lower is more sensitive)"""
        return sorted(ic50_predictions.items(), key=lambda x: x[1])
    
    def _calculate_missing_ratio(self, data: Dict) -> float:
        """Calculate ratio of missing data"""
        if not data:
            return 1.0
        
        missing_count = sum(1 for v in data.values() if v is None or v == "")
        return missing_count / len(data)
    
    def _format_prediction(self, result: PredictionResult, analysis_type: str) -> str:
        """Format prediction based on analysis type"""
        if isinstance(result, SurvivalResult):
            return f"Risk Group: {result.risk_group.upper()} | Log-Hazard Ratio: {result.log_hazard_ratio:.2f}"
        elif isinstance(result, SubtypeResult):
            return f"Predicted Subtype: {result.predicted_subtype} | Probability: {result.probability_distribution[result.predicted_subtype]:.2f}"
        elif isinstance(result, DrugResponseResult):
            top_drug = result.ranked_drugs[0]
            return f"Most Sensitive Drug: {top_drug[0]} (IC50: {top_drug[1]:.2f} µM)"
        elif isinstance(result, TreatmentResult):
            top_treatment = result.ranked_treatments[0]
            return f"Top Recommendation: {top_treatment[0]} (Q-value: {top_treatment[1]:.2f})"
        else:
            return str(result.prediction)
    
    def _format_clinical_rationale(self, result: PredictionResult, analysis_type: str) -> str:
        """Format clinical rationale based on analysis type"""
        if isinstance(result, DrugResponseResult):
            return result.molecular_rationale
        elif isinstance(result, TreatmentResult):
            return result.clinical_rationale
        elif isinstance(result, SurvivalResult):
            return result.km_interpretation
        else:
            return f"Prediction driven by key features: {', '.join(result.features[:3])}"
    
    def _generate_survival_caveats(self, patient_data: Dict, validation_issues: List[str]) -> List[str]:
        """Generate survival analysis caveats"""
        caveats = []
        
        if validation_issues:
            caveats.extend(validation_issues)
        
        # Check data quality flags
        if self._calculate_missing_ratio(patient_data) > config.MISSING_DATA_THRESHOLD:
            caveats.append("High missing data ratio may affect prediction reliability")
        
        # Add model-specific caveats
        caveats.append("Survival predictions are probabilistic estimates, not guarantees")
        caveats.append("Model trained on historical data - current treatment advances may not be reflected")
        
        return caveats
    
    def _generate_subtype_caveats(self, patient_data: Dict, validation_issues: List[str], is_uncertain: bool) -> List[str]:
        """Generate subtype detection caveats"""
        caveats = []
        
        if validation_issues:
            caveats.extend(validation_issues)
        
        if is_uncertain:
            top_2 = " and ".join([f"{s} ({p:.2f})" for s, p in self._get_top_subtypes({}, 2)])
            caveats.append(f"Classification uncertain: {top_2} probabilities are within margin - biopsy confirmation advised")
        
        caveats.append("Molecular classification should be confirmed with histopathology")
        
        return caveats
    
    def _generate_drug_caveats(self, patient_data: Dict, validation_issues: List[str]) -> List[str]:
        """Generate drug response caveats"""
        caveats = []
        
        if validation_issues:
            caveats.extend(validation_issues)
        
        caveats.append("IC50 predictions are in vitro estimates - in vivo response may differ")
        caveats.append("Drug sensitivity predictions should be validated with clinical trials")
        caveats.append("Consider patient comorbidities and contraindications")
        
        return caveats
    
    def _generate_treatment_caveats(self, patient_data: Dict, validation_issues: List[str]) -> List[str]:
        """Generate treatment recommendation caveats"""
        caveats = []
        
        if validation_issues:
            caveats.extend(validation_issues)
        
        caveats.append("Treatment recommendations should be cross-referenced with NCCN guidelines")
        caveats.append("Consider patient preferences and quality of life factors")
        caveats.append("Clinical trials may offer additional options")
        
        return caveats
    
    def _generate_survival_next_steps(self, patient_data: Dict, prediction_data: Dict) -> List[str]:
        """Generate survival analysis next steps"""
        steps = []
        
        steps.append("Review complete clinical picture including comorbidities")
        steps.append("Consider additional prognostic factors (performance status, lab values)")
        steps.append("Discuss prognosis and treatment goals with patient")
        
        if "stage" not in patient_data:
            steps.append("Confirm cancer staging with appropriate imaging")
        
        return steps
    
    def _generate_subtype_next_steps(self, patient_data: Dict, prediction_data: Dict, is_uncertain: bool) -> List[str]:
        """Generate subtype detection next steps"""
        steps = []
        
        steps.append("Confirm molecular findings with tissue biopsy")
        steps.append("Review IHC staining results for subtype confirmation")
        
        if is_uncertain:
            steps.append("Consider additional molecular testing to resolve classification uncertainty")
        
        steps.append("Cross-reference with clinical presentation and imaging")
        
        return steps
    
    def _generate_drug_next_steps(self, patient_data: Dict, prediction_data: Dict) -> List[str]:
        """Generate drug response next steps"""
        steps = []
        
        steps.append("Review drug-drug interactions with current medications")
        steps.append("Check renal and hepatic function for drug clearance")
        steps.append("Consider patient's prior treatment history and responses")
        steps.append("Review clinical trial eligibility for targeted therapies")
        
        return steps
    
    def _generate_treatment_next_steps(self, patient_data: Dict, prediction_data: Dict) -> List[str]:
        """Generate treatment recommendation next steps"""
        steps = []
        
        steps.append("Review current NCCN guidelines for cancer type and stage")
        steps.append("Assess patient's fitness for proposed treatment regimen")
        steps.append("Discuss treatment options, benefits, and risks with patient")
        steps.append("Consider multidisciplinary tumor board review")
        
        return steps
    
    def _generate_molecular_rationale(self, patient_data: Dict, prediction_data: Dict) -> str:
        """Generate molecular rationale for drug response"""
        rationale_parts = []
        
        # Check for actionable mutations
        mutations = patient_data.get("mutations", {})
        if "TP53" in mutations and mutations["TP53"] == "mutated":
            rationale_parts.append("TP53 loss-of-function may increase sensitivity to DNA-damaging agents")
        
        if "KRAS" in mutations and "G12C" in str(mutations["KRAS"]):
            rationale_parts.append("KRAS G12C mutation predicts sensitivity to KRAS G12C inhibitors")
        
        if "EGFR" in mutations and any(exon in str(mutations["EGFR"]) for exon in ["exon 19", "L858R"]):
            rationale_parts.append("EGFR activating mutations predict sensitivity to EGFR TKIs")
        
        # Add pathway-level rationale
        pathway_scores = patient_data.get("pathway_scores", {})
        if "HALLMARK_DNA_REPAIR" in pathway_scores and pathway_scores["HALLMARK_DNA_REPAIR"] < 0:
            rationale_parts.append("Deficient DNA repair pathway suggests sensitivity to platinum chemotherapy")
        
        if not rationale_parts:
            rationale_parts.append("Molecular profile suggests standard chemotherapy sensitivity")
        
        return " ".join(rationale_parts)
    
    def _generate_clinical_rationale(self, patient_data: Dict, prediction_data: Dict) -> str:
        """Generate clinical rationale for treatment recommendation"""
        rationale_parts = []
        
        # Stage-based rationale
        stage = patient_data.get("stage", "")
        if "III" in stage:
            rationale_parts.append("Stage III disease warrants definitive treatment with curative intent")
        elif "IV" in stage:
            rationale_parts.append("Stage IV disease requires systemic therapy for disease control")
        
        # Performance status rationale
        ecog = patient_data.get("ecog_score", 0)
        if ecog <= 1:
            rationale_parts.append("Good performance status supports aggressive treatment approach")
        elif ecog >= 2:
            rationale_parts.append("Limited performance status suggests less intensive treatment")
        
        # Molecular rationale
        mutations = patient_data.get("mutations", {})
        if any(target in mutations for target in ["EGFR", "ALK", "ROS1", "BRAF"]):
            rationale_parts.append("Actionable molecular alterations support targeted therapy")
        
        # Prior treatment rationale
        prior_therapy = patient_data.get("prior_therapy", [])
        if not prior_therapy:
            rationale_parts.append("Treatment-naïve patient allows for standard first-line approach")
        else:
            rationale_parts.append(f"Prior {len(prior_therapy)} lines of therapy influence current recommendations")
        
        return " ".join(rationale_parts) if rationale_parts else "Standard treatment approach based on clinical guidelines"
