"""
Explainability utilities for KAIROS models

Provides model explainability using SHAP, LIME, and gradient-based methods
to help clinicians understand model predictions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging
import shap
import lime
import lime.lime_tabular

from ..core.config import config


class Explainer:
    """
    Model explainability utilities for KAIROS
    
    Provides multiple explanation methods to help clinicians
    understand and trust model predictions.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Initialize SHAP explainer
        self.shap_explainer = None
        self.lime_explainer = None
        
        # Feature names cache
        self._feature_names_cache = {}
    
    def explain_survival(
        self,
        patient_data: Dict[str, Any],
        prediction_data: Dict[str, Any],
        model: Any
    ) -> Dict[str, Any]:
        """
        Explain survival analysis prediction
        
        Args:
            patient_data: Patient data dictionary
            prediction_data: Model prediction data
            model: Trained survival model
            
        Returns:
            Explanation dictionary with feature importance
        """
        # Get feature importance from model
        feature_importance = model.get_feature_importance(patient_data, method="gradient")
        
        # Sort features by importance
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Get top features
        top_features = [name for name, _ in sorted_features[:5]]
        
        # Generate clinical interpretation
        clinical_interpretation = self._interpret_survival_features(
            top_features, feature_importance, patient_data
        )
        
        return {
            "top_features": top_features,
            "feature_importance": dict(sorted_features[:10]),
            "clinical_interpretation": clinical_interpretation,
            "method": "gradient_based"
        }
    
    def explain_subtype(
        self,
        patient_data: Dict[str, Any],
        prediction_data: Dict[str, Any],
        model: Any
    ) -> Dict[str, Any]:
        """
        Explain cancer subtype classification
        
        Args:
            patient_data: Patient data dictionary
            prediction_data: Model prediction data
            model: Trained subtype classifier
            
        Returns:
            Explanation dictionary with feature importance
        """
        # Get feature importance from model
        feature_importance = model.get_feature_importance(patient_data, method="gradient")
        
        # Sort features by importance
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Get top features
        top_features = [name for name, _ in sorted_features[:5]]
        
        # Generate clinical interpretation
        clinical_interpretation = self._interpret_subtype_features(
            top_features, feature_importance, patient_data, prediction_data
        )
        
        # Get attention weights if available
        attention_weights = prediction_data.get("attention_weights", [])
        
        return {
            "top_features": top_features,
            "feature_importance": dict(sorted_features[:10]),
            "clinical_interpretation": clinical_interpretation,
            "attention_weights": attention_weights,
            "method": "gradient_based"
        }
    
    def explain_drug_response(
        self,
        patient_data: Dict[str, Any],
        prediction_data: Dict[str, Any],
        model: Any
    ) -> Dict[str, Any]:
        """
        Explain drug response prediction
        
        Args:
            patient_data: Patient data dictionary
            prediction_data: Model prediction data
            model: Trained drug response predictor
            
        Returns:
            Explanation dictionary with feature importance
        """
        # Get top predicted drug
        ic50_values = prediction_data["ic50_values"]
        top_drug = min(ic50_values.items(), key=lambda x: x[1])[0]
        
        # Get feature importance for top drug
        feature_importance = model.get_feature_importance(patient_data, top_drug)
        
        # Sort features by importance
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Get top features
        top_features = [name for name, _ in sorted_features[:5]]
        
        # Generate clinical interpretation
        clinical_interpretation = self._interpret_drug_features(
            top_features, feature_importance, patient_data, top_drug
        )
        
        return {
            "top_features": top_features,
            "feature_importance": dict(sorted_features[:10]),
            "clinical_interpretation": clinical_interpretation,
            "target_drug": top_drug,
            "method": "gradient_based"
        }
    
    def explain_treatment(
        self,
        patient_data: Dict[str, Any],
        prediction_data: Dict[str, Any],
        model: Any
    ) -> Dict[str, Any]:
        """
        Explain treatment recommendation
        
        Args:
            patient_data: Patient data dictionary
            prediction_data: Model prediction data
            model: Trained treatment recommender
            
        Returns:
            Explanation dictionary with feature importance
        """
        # Get feature importance from model
        feature_importance = model.get_feature_importance(patient_data, method="gradient")
        
        # Sort features by importance
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Get top features
        top_features = [name for name, _ in sorted_features[:5]]
        
        # Generate clinical interpretation
        clinical_interpretation = self._interpret_treatment_features(
            top_features, feature_importance, patient_data, prediction_data
        )
        
        return {
            "top_features": top_features,
            "feature_importance": dict(sorted_features[:10]),
            "clinical_interpretation": clinical_interpretation,
            "method": "gradient_based"
        }
    
    def _interpret_survival_features(
        self,
        top_features: List[str],
        feature_importance: Dict[str, float],
        patient_data: Dict[str, Any]
    ) -> str:
        """Generate clinical interpretation for survival features"""
        interpretations = []
        
        for feature in top_features[:3]:  # Top 3 features
            importance = feature_importance[feature]
            
            if feature.startswith("mutation_"):
                gene = feature.replace("mutation_", "")
                mutation_status = patient_data.get("mutations", {}).get(gene, "wild-type")
                if mutation_status == "mutated":
                    interpretations.append(f"{gene} mutation increases mortality risk (importance: {importance:.3f})")
                else:
                    interpretations.append(f"Wild-type {gene} associated with better prognosis (importance: {importance:.3f})")
            
            elif feature.startswith("clinical_"):
                clinical_feature = feature.replace("clinical_", "")
                if clinical_feature == "stage":
                    stage = patient_data.get("stage", "Unknown")
                    interpretations.append(f"Advanced stage ({stage}) contributes to higher risk (importance: {importance:.3f})")
                elif clinical_feature == "age":
                    age = patient_data.get("age", 0)
                    if age > 70:
                        interpretations.append(f"Advanced age ({age}) increases mortality risk (importance: {importance:.3f})")
                elif clinical_feature == "ecog_score":
                    ecog = patient_data.get("ecog_score", 0)
                    if ecog >= 2:
                        interpretations.append(f"Poor performance status (ECOG {ecog}) worsens prognosis (importance: {importance:.3f})")
            
            elif feature.startswith("pathway_"):
                pathway = feature.replace("pathway_", "")
                pathway_score = patient_data.get("pathway_scores", {}).get(pathway, 0)
                if pathway_score > 0.5:
                    interpretations.append(f"High {pathway} activity associated with aggressive disease (importance: {importance:.3f})")
        
        return "; ".join(interpretations) if interpretations else "Key clinical and genomic factors drive survival prediction"
    
    def _interpret_subtype_features(
        self,
        top_features: List[str],
        feature_importance: Dict[str, float],
        patient_data: Dict[str, Any],
        prediction_data: Dict[str, Any]
    ) -> str:
        """Generate clinical interpretation for subtype features"""
        interpretations = []
        
        # Get predicted subtype
        predicted_subtype = prediction_data.get("predicted_subtype", "Unknown")
        
        for feature in top_features[:3]:  # Top 3 features
            importance = feature_importance[feature]
            
            if feature.startswith("mutation_"):
                gene = feature.replace("mutation_", "")
                mutation_status = patient_data.get("mutations", {}).get(gene, "wild-type")
                
                # Gene-specific interpretations
                if gene == "TP53" and mutation_status == "mutated":
                    interpretations.append(f"TP53 mutation suggests high-grade tumor (importance: {importance:.3f})")
                elif gene == "EGFR" and mutation_status == "mutated":
                    interpretations.append(f"EGFR mutation indicates lung adenocarcinoma (importance: {importance:.3f})")
                elif gene == "BRCA1" and mutation_status == "mutated":
                    interpretations.append(f"BRCA1 mutation suggests breast/ovarian cancer (importance: {importance:.3f})")
                else:
                    interpretations.append(f"{gene} status contributes to {predicted_subtype} classification (importance: {importance:.3f})")
            
            elif feature.startswith("pathway_"):
                pathway = feature.replace("pathway_", "")
                pathway_score = patient_data.get("pathway_scores", {}).get(pathway, 0)
                
                # Pathway-specific interpretations
                if "HORMONE" in pathway and pathway_score > 0.5:
                    interpretations.append(f"Hormone-related pathway activity suggests hormone-sensitive tumor (importance: {importance:.3f})")
                elif "DNA_REPAIR" in pathway and pathway_score < -0.5:
                    interpretations.append(f"DNA repair deficiency suggests specific cancer subtype (importance: {importance:.3f})")
                else:
                    interpretations.append(f"{pathway} pathway pattern supports {predicted_subtype} diagnosis (importance: {importance:.3f})")
        
        return "; ".join(interpretations) if interpretations else f"Key molecular patterns support {predicted_subtype} classification"
    
    def _interpret_drug_features(
        self,
        top_features: List[str],
        feature_importance: Dict[str, float],
        patient_data: Dict[str, Any],
        drug_name: str
    ) -> str:
        """Generate clinical interpretation for drug response features"""
        interpretations = []
        
        for feature in top_features[:3]:  # Top 3 features
            importance = feature_importance[feature]
            
            if feature.startswith("mutation_"):
                gene = feature.replace("mutation_", "")
                mutation_status = patient_data.get("mutations", {}).get(gene, "wild-type")
                
                # Drug-gene specific interpretations
                if gene == "TP53" and mutation_status == "mutated":
                    interpretations.append(f"TP53 mutation may increase sensitivity to DNA-damaging agents (importance: {importance:.3f})")
                elif gene == "EGFR" and mutation_status == "mutated":
                    interpretations.append(f"EGFR mutation predicts response to EGFR inhibitors (importance: {importance:.3f})")
                elif gene == "KRAS" and "G12C" in str(mutation_status):
                    interpretations.append(f"KRAS G12C mutation predicts response to KRAS inhibitors (importance: {importance:.3f})")
                else:
                    interpretations.append(f"{gene} status influences {drug_name} response (importance: {importance:.3f})")
            
            elif feature.startswith("pathway_"):
                pathway = feature.replace("pathway_", "")
                pathway_score = patient_data.get("pathway_scores", {}).get(pathway, 0)
                
                # Pathway-drug specific interpretations
                if "DNA_REPAIR" in pathway and pathway_score < -0.5:
                    interpretations.append(f"DNA repair deficiency suggests platinum sensitivity (importance: {importance:.3f})")
                elif "ANGIOGENESIS" in pathway and pathway_score > 0.5:
                    interpretations.append(f"High angiogenesis activity suggests anti-angiogenic therapy benefit (importance: {importance:.3f})")
                else:
                    interpretations.append(f"{pathway} pathway activity affects {drug_name} efficacy (importance: {importance:.3f})")
            
            elif feature == "molecular_fingerprint":
                interpretations.append(f"Drug molecular properties drive predicted response (importance: {importance:.3f})")
        
        return "; ".join(interpretations) if interpretations else f"Key molecular factors predict {drug_name} response"
    
    def _interpret_treatment_features(
        self,
        top_features: List[str],
        feature_importance: Dict[str, float],
        patient_data: Dict[str, Any],
        prediction_data: Dict[str, Any]
    ) -> str:
        """Generate clinical interpretation for treatment features"""
        interpretations = []
        
        # Get top recommended treatment
        ranked_treatments = prediction_data.get("ranked_treatments", [])
        top_treatment = ranked_treatments[0][0] if ranked_treatments else "Unknown"
        
        for feature in top_features[:3]:  # Top 3 features
            importance = feature_importance[feature]
            
            if feature.startswith("clinical_"):
                clinical_feature = feature.replace("clinical_", "")
                
                if clinical_feature == "stage":
                    stage = patient_data.get("stage", "Unknown")
                    interpretations.append(f"Cancer stage ({stage}) guides treatment intensity (importance: {importance:.3f})")
                elif clinical_feature == "ecog_score":
                    ecog = patient_data.get("ecog_score", 0)
                    interpretations.append(f"Performance status (ECOG {ecog}) influences treatment tolerance (importance: {importance:.3f})")
                elif clinical_feature == "prior_therapies":
                    prior_count = len(patient_data.get("prior_therapy", []))
                    interpretations.append(f"Prior therapies ({prior_count}) affect current treatment choice (importance: {importance:.3f})")
                else:
                    interpretations.append(f"{clinical_feature} impacts treatment recommendation (importance: {importance:.3f})")
            
            elif feature.startswith("mutation_"):
                gene = feature.replace("mutation_", "")
                mutation_status = patient_data.get("mutations", {}).get(gene, "wild-type")
                
                # Gene-treatment specific interpretations
                if gene == "EGFR" and mutation_status == "mutated":
                    interpretations.append(f"EGFR mutation supports targeted therapy recommendation (importance: {importance:.3f})")
                elif gene == "TP53" and mutation_status == "mutated":
                    interpretations.append(f"TP53 mutation may favor immunotherapy approach (importance: {importance:.3f})")
                else:
                    interpretations.append(f"{gene} status guides personalized treatment (importance: {importance:.3f})")
            
            elif feature.startswith("pathway_"):
                pathway = feature.replace("pathway_", "")
                pathway_score = patient_data.get("pathway_scores", {}).get(pathway, 0)
                
                if "IMMUNE" in pathway and pathway_score > 0.5:
                    interpretations.append(f"High immune activity suggests immunotherapy benefit (importance: {importance:.3f})")
                elif "PROLIFERATION" in pathway and pathway_score > 0.5:
                    interpretations.append(f"High proliferation activity supports chemotherapy (importance: {importance:.3f})")
                else:
                    interpretations.append(f"{pathway} pathway influences treatment selection (importance: {importance:.3f})")
        
        return "; ".join(interpretations) if interpretations else f"Key clinical and molecular factors support {top_treatment} recommendation"
    
    def generate_shap_explanation(
        self,
        model: Any,
        patient_data: Dict[str, Any],
        background_data: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Generate SHAP explanation for model prediction
        
        Args:
            model: Trained model
            patient_data: Patient data dictionary
            background_data: Background data for SHAP explainer
            
        Returns:
            SHAP explanation dictionary
        """
        try:
            # Prepare patient features
            features = self._prepare_features_for_shap(patient_data, model)
            
            # Initialize SHAP explainer if needed
            if self.shap_explainer is None:
                if background_data is not None:
                    self.shap_explainer = shap.KernelExplainer(model.predict, background_data)
                else:
                    # Use simple background
                    background = np.zeros((1, features.shape[1]))
                    self.shap_explainer = shap.KernelExplainer(model.predict, background)
            
            # Calculate SHAP values
            shap_values = self.shap_explainer.shap_values(features)
            
            # Get feature names
            feature_names = self._get_feature_names(model)
            
            # Create explanation
            explanation = {
                "shap_values": shap_values[0].tolist() if isinstance(shap_values, list) else shap_values.tolist(),
                "feature_names": feature_names,
                "base_value": self.shap_explainer.expected_value,
                "method": "shap_kernel"
            }
            
            return explanation
        
        except Exception as e:
            self.logger.warning(f"SHAP explanation failed: {e}")
            return {"error": str(e), "method": "shap_kernel"}
    
    def generate_lime_explanation(
        self,
        model: Any,
        patient_data: Dict[str, Any],
        training_data: np.ndarray,
        feature_names: List[str]
    ) -> Dict[str, Any]:
        """
        Generate LIME explanation for model prediction
        
        Args:
            model: Trained model
            patient_data: Patient data dictionary
            training_data: Training data for LIME explainer
            feature_names: List of feature names
            
        Returns:
            LIME explanation dictionary
        """
        try:
            # Initialize LIME explainer
            if self.lime_explainer is None:
                self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
                    training_data,
                    feature_names=feature_names,
                    mode="regression",  # or "classification" depending on model
                    discretize_continuous=True
                )
            
            # Prepare patient features
            features = self._prepare_features_for_lime(patient_data, model)
            
            # Generate explanation
            explanation = self.lime_explainer.explain_instance(
                features,
                model.predict,
                num_features=10
            )
            
            # Extract explanation data
            lime_data = {
                "local_exp": explanation.local_exp,
                "intercept": explanation.intercept,
                "predicted_value": explanation.predicted_value,
                "feature_names": feature_names,
                "method": "lime_tabular"
            }
            
            return lime_data
        
        except Exception as e:
            self.logger.warning(f"LIME explanation failed: {e}")
            return {"error": str(e), "method": "lime_tabular"}
    
    def _prepare_features_for_shap(self, patient_data: Dict[str, Any], model: Any) -> np.ndarray:
        """Prepare patient features for SHAP explanation"""
        # This would need to be model-specific
        # For now, return a simple feature array
        return np.array([[1.0] * 100])  # Placeholder
    
    def _prepare_features_for_lime(self, patient_data: Dict[str, Any], model: Any) -> np.ndarray:
        """Prepare patient features for LIME explanation"""
        # This would need to be model-specific
        # For now, return a simple feature array
        return np.array([1.0] * 100)  # Placeholder
    
    def _get_feature_names(self, model: Any) -> List[str]:
        """Get feature names for the model"""
        # This would need to be model-specific
        # For now, return generic feature names
        return [f"feature_{i}" for i in range(100)]
