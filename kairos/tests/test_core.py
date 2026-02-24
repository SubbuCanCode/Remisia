"""
Test suite for KAIROS core functionality
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch
import torch

from kairos.core.kairos import Kairos
from kairos.core.config import config
from kairos.utils.validation import DataValidator


class TestKairosCore:
    """Test cases for KAIROS core functionality"""
    
    @pytest.fixture
    def sample_patient_data(self):
        """Sample patient data for testing"""
        return {
            "clinical": {
                "age": 65,
                "sex": "male",
                "stage": "III",
                "ecog_score": 1,
                "tumor_size": 4.5,
                "lymph_nodes": 2,
                "metastatic_sites": 0,
                "performance_status": 80.0,
                "weight_loss": 5.0,
                "comorbidities": 1,
                "family_history": 0,
                "smoking_status": 1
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
                    "EGFR": "wild-type",
                    "BRCA1": "wild-type",
                    "BRCA2": "wild-type"
                },
                "cnv": {
                    "MYC": 2.5,
                    "CDKN2A": -1.5,
                    "TP53": 1.0
                },
                "pathway_scores": {
                    "HALLMARK_P53_PATHWAY": 0.8,
                    "HALLMARK_DNA_REPAIR": -0.3,
                    "HALLMARK_APOPTOSIS": 0.5,
                    "HALLMARK_CELL_CYCLE": 0.6
                }
            },
            "treatment_history": {
                "prior_therapy": ["Surgery", "Radiation"],
                "prior_responses": ["Complete response", "Partial response"]
            }
        }
    
    @pytest.fixture
    def mock_kairos(self):
        """Mock KAIROS instance for testing"""
        with patch('kairos.core.kairos.DeepSurvModel'), \
             patch('kairos.core.kairos.CancerSubtypeClassifier'), \
             patch('kairos.core.kairos.DrugResponsePredictor'), \
             patch('kairos.core.kairos.TreatmentRecommender'):
            
            kairos = Kairos()
            # Set models as trained for testing
            kairos.survival_model.is_trained = True
            kairos.survival_model.c_index = 0.75
            kairos.subtype_classifier.is_trained = True
            kairos.subtype_classifier.accuracy = 0.85
            kairos.drug_response_predictor.is_trained = True
            kairos.drug_response_predictor.r2_score = 0.65
            kairos.treatment_recommender.is_trained = True
            kairos.treatment_recommender.success_rate = 0.70
            
            return kairos
    
    def test_kairos_initialization(self):
        """Test KAIROS initialization"""
        with patch('kairos.core.kairos.DeepSurvModel'), \
             patch('kairos.core.kairos.CancerSubtypeClassifier'), \
             patch('kairos.core.kairos.DrugResponsePredictor'), \
             patch('kairos.core.kairos.TreatmentRecommender'):
            
            kairos = Kairos()
            
            assert kairos.survival_model is not None
            assert kairos.subtype_classifier is not None
            assert kairos.drug_response_predictor is not None
            assert kairos.treatment_recommender is not None
            assert kairos.explainer is not None
    
    def test_survival_analysis(self, mock_kairos, sample_patient_data):
        """Test survival analysis functionality"""
        # Mock the survival model prediction
        mock_kairos.survival_model.predict.return_value = {
            "log_hazard_ratio": 0.5,
            "confidence": 0.8,
            "c_index": 0.75
        }
        
        # Mock feature importance
        mock_kairos.survival_model.get_feature_importance.return_value = {
            "age": 0.3,
            "stage": 0.25,
            "TP53_mutation": 0.2,
            "ecog_score": 0.15,
            "performance_status": 0.1
        }
        
        result = mock_kairos.analyze_survival(sample_patient_data)
        
        assert result.log_hazard_ratio == 0.5
        assert result.confidence == 0.8
        assert result.risk_group == "medium"  # Based on log_hazard_ratio
        assert result.c_index == 0.75
        assert len(result.features) > 0
        assert len(result.caveats) > 0
        assert len(result.next_steps) > 0
    
    def test_subtype_detection(self, mock_kairos, sample_patient_data):
        """Test cancer subtype detection functionality"""
        # Mock the subtype classifier prediction
        mock_kairos.subtype_classifier.predict.return_value = {
            "probabilities": {
                "LUAD": 0.65,
                "BRCA": 0.20,
                "COAD": 0.10,
                "PRAD": 0.05
            },
            "confidence": 0.75,
            "attention_weights": [0.3, 0.25, 0.25, 0.2]
        }
        
        # Mock feature importance
        mock_kairos.subtype_classifier.get_feature_importance.return_value = {
            "mutation_TP53": 0.3,
            "mutation_EGFR": 0.25,
            "pathway_HALLMARK_APOPTOSIS": 0.2,
            "clinical_stage": 0.15,
            "mutation_KRAS": 0.1
        }
        
        result = mock_kairos.detect_subtype(sample_patient_data)
        
        assert result.predicted_subtype == "LUAD"
        assert result.probability_distribution["LUAD"] == 0.65
        assert len(result.top_3_subtypes) == 3
        assert result.top_3_subtypes[0] == ("LUAD", 0.65)
        assert len(result.features) > 0
        assert len(result.caveats) > 0
        assert len(result.next_steps) > 0
    
    def test_drug_response_prediction(self, mock_kairos, sample_patient_data):
        """Test drug response prediction functionality"""
        # Mock the drug response predictor
        mock_kairos.drug_response_predictor.predict.return_value = {
            "ic50_values": {
                "Cisplatin": 0.5,
                "Carboplatin": 1.2,
                "Paclitaxel": 2.8,
                "Pembrolizumab": 5.5,
                "Sotorasib": 15.0
            },
            "confidence": 0.70,
            "r2_score": 0.65
        }
        
        # Mock feature importance
        mock_kairos.drug_response_predictor.get_feature_importance.return_value = {
            "mutation_TP53": 0.3,
            "pathway_HALLMARK_DNA_REPAIR": 0.25,
            "molecular_fingerprint": 0.2,
            "cnv_MYC": 0.15,
            "mutation_BRCA1": 0.1
        }
        
        result = mock_kairos.predict_drug_response(sample_patient_data)
        
        assert result.prediction == "Cisplatin"  # Most sensitive (lowest IC50)
        assert result.ic50_predictions["Cisplatin"] == 0.5
        assert len(result.ranked_drugs) == 5
        assert result.ranked_drugs[0] == ("Cisplatin", 0.5)
        assert len(result.features) > 0
        assert len(result.caveats) > 0
        assert len(result.next_steps) > 0
    
    def test_treatment_recommendation(self, mock_kairos, sample_patient_data):
        """Test treatment recommendation functionality"""
        # Mock the treatment recommender
        mock_kairos.treatment_recommender.predict.return_value = {
            "ranked_treatments": [
                ("Carboplatin + Paclitaxel", 0.85),
                ("Chemo + Immunotherapy", 0.78),
                ("EGFR TKI", 0.45),
                ("Pembrolizumab monotherapy", 0.35),
                ("FOLFOX", 0.25)
            ],
            "confidence": 0.72,
            "success_rate": 0.70
        }
        
        # Mock feature importance
        mock_kairos.treatment_recommender.get_feature_importance.return_value = {
            "clinical_stage": 0.3,
            "mutation_TP53": 0.25,
            "clinical_ecog_score": 0.2,
            "pathway_HALLMARK_APOPTOSIS": 0.15,
            "clinical_prior_therapies": 0.1
        }
        
        result = mock_kairos.recommend_treatment(sample_patient_data)
        
        assert result.prediction == "Carboplatin + Paclitaxel"
        assert len(result.ranked_treatments) == 5
        assert result.ranked_treatments[0] == ("Carboplatin + Paclitaxel", 0.85)
        assert len(result.features) > 0
        assert len(result.caveats) > 0
        assert len(result.next_steps) > 0
    
    def test_response_formatting(self, mock_kairos, sample_patient_data):
        """Test response formatting according to KAIROS standards"""
        # Mock survival analysis result
        mock_result = Mock()
        mock_result.log_hazard_ratio = 0.5
        mock_result.confidence = 0.8
        mock_result.features = ["age", "stage", "TP53_mutation"]
        mock_result.feature_importance = {"age": 0.3, "stage": 0.25, "TP53_mutation": 0.2}
        mock_result.caveats = ["High missing data ratio", "Model uncertainty"]
        mock_result.next_steps = ["Order PDL1 IHC", "Review NCCN guidelines"]
        
        formatted_response = mock_kairos.format_response(mock_result, "survival")
        
        assert "**[SURVIVAL PREDICTION]**" in formatted_response
        assert "**[CONFIDENCE]**" in formatted_response
        assert "**[CLINICAL RATIONALE]**" in formatted_response
        assert "**[CAVEATS & FLAGS]**" in formatted_response
        assert "**[RECOMMENDED NEXT STEPS]**" in formatted_response
        assert "Risk Group:" in formatted_response
        assert "Model confidence:" in formatted_response
    
    def test_data_validation_integration(self, sample_patient_data):
        """Test data validation integration"""
        validator = DataValidator()
        
        # Test valid data
        is_valid, errors, warnings = validator.validate_patient_data(sample_patient_data)
        assert is_valid
        assert len(errors) == 0
        
        # Test invalid data
        invalid_data = sample_patient_data.copy()
        invalid_data["clinical"]["age"] = 150  # Invalid age
        invalid_data["clinical"]["stage"] = "V"  # Invalid stage
        
        is_valid, errors, warnings = validator.validate_patient_data(invalid_data)
        assert not is_valid
        assert len(errors) > 0
        assert any("age" in error for error in errors)
        assert any("stage" in error for error in errors)
    
    def test_phi_detection(self):
        """Test PHI detection in patient data"""
        validator = DataValidator()
        
        # Test data with PHI
        phi_data = {
            "clinical": {
                "age": 65,
                "sex": "male",
                "stage": "III",
                "name": "John Doe",  # PHI
                "ssn": "123-45-6789",  # PHI
                "phone": "555-123-4567"  # PHI
            }
        }
        
        is_valid, errors, warnings = validator.validate_patient_data(phi_data)
        assert not is_valid
        assert any("PHI" in error for error in errors)
    
    def test_confidence_calculation(self, mock_kairos, sample_patient_data):
        """Test confidence calculation for predictions"""
        # Test with complete data
        mock_kairos.survival_model.predict.return_value = {
            "log_hazard_ratio": 0.5,
            "confidence": 0.8,
            "c_index": 0.75
        }
        
        result = mock_kairos.analyze_survival(sample_patient_data)
        assert 0 <= result.confidence <= 1
        
        # Test with incomplete data
        incomplete_data = sample_patient_data.copy()
        incomplete_data["clinical"]["age"] = None
        incomplete_data["genomic"]["mutations"] = {}
        
        result = mock_kairos.analyze_survival(incomplete_data)
        assert result.confidence < 0.8  # Should be lower due to missing data
    
    def test_risk_group_determination(self, mock_kairos):
        """Test risk group determination logic"""
        # Test high risk
        assert mock_kairos._determine_risk_group(1.0) == "high"
        assert mock_kairos._determine_risk_group(0.8) == "high"
        
        # Test low risk
        assert mock_kairos._determine_risk_group(-1.0) == "low"
        assert mock_kairos._determine_risk_group(-0.8) == "low"
        
        # Test medium risk
        assert mock_kairos._determine_risk_group(0.0) == "medium"
        assert mock_kairos._determine_risk_group(0.3) == "medium"
        assert mock_kairos._determine_risk_group(-0.3) == "medium"
    
    def test_uncertainty_detection(self, mock_kairos):
        """Test uncertainty detection in subtype classification"""
        # Test certain classification
        certain_subtypes = [("LUAD", 0.8), ("BRCA", 0.15), ("COAD", 0.05)]
        assert not mock_kairos._check_classification_uncertainty(certain_subtypes)
        
        # Test uncertain classification
        uncertain_subtypes = [("LUAD", 0.48), ("BRCA", 0.45), ("COAD", 0.07)]
        assert mock_kairos._check_classification_uncertainty(uncertain_subtypes)
        
        # Test edge case
        edge_subtypes = [("LUAD", 0.52), ("BRCA", 0.48), ("COAD", 0.0)]
        assert mock_kairos._check_classification_uncertainty(edge_subtypes)
    
    def test_molecular_rationale_generation(self, mock_kairos, sample_patient_data):
        """Test molecular rationale generation for drug response"""
        patient_data = sample_patient_data.copy()
        patient_data["genomic"]["mutations"]["TP53"] = "mutated"
        patient_data["genomic"]["mutations"]["KRAS"] = "G12C"
        patient_data["genomic"]["mutations"]["EGFR"] = "exon 19 deletion"
        
        rationale = mock_kairos._generate_molecular_rationale(patient_data, {})
        
        assert "TP53" in rationale
        assert "KRAS G12C" in rationale
        assert "EGFR" in rationale
        assert "DNA-damaging" in rationale
    
    def test_clinical_rationale_generation(self, mock_kairos, sample_patient_data):
        """Test clinical rationale generation for treatment recommendations"""
        rationale = mock_kairos._generate_clinical_rationale(sample_patient_data, {})
        
        assert "Stage III" in rationale
        assert "ECOG 1" in rationale
        assert "curative intent" in rationale
        assert "good performance status" in rationale
    
    def test_missing_data_calculation(self, mock_kairos):
        """Test missing data ratio calculation"""
        # Test complete data
        complete_data = {"age": 65, "sex": "male", "stage": "III"}
        assert mock_kairos._calculate_missing_ratio(complete_data) == 0.0
        
        # Test partial missing data
        partial_data = {"age": 65, "sex": None, "stage": "III"}
        assert mock_kairos._calculate_missing_ratio(partial_data) == 0.25
        
        # Test all missing data
        empty_data = {"age": None, "sex": None, "stage": None}
        assert mock_kairos._calculate_missing_ratio(empty_data) == 1.0
        
        # Test empty dictionary
        assert mock_kairos._calculate_missing_ratio({}) == 1.0
    
    def test_error_handling(self, mock_kairos, sample_patient_data):
        """Test error handling in KAIROS methods"""
        # Test with untrained models
        mock_kairos.survival_model.is_trained = False
        
        # Should still work but with warning
        result = mock_kairos.analyze_survival(sample_patient_data)
        assert result is not None
        assert result.confidence <= 0.95  # Should be penalized for untrained model
    
    def test_feature_importance_extraction(self, mock_kairos, sample_patient_data):
        """Test feature importance extraction"""
        # Mock feature importance for survival model
        mock_kairos.survival_model.get_feature_importance.return_value = {
            "age": 0.3,
            "stage": 0.25,
            "TP53_mutation": 0.2,
            "ecog_score": 0.15,
            "performance_status": 0.1
        }
        
        importance = mock_kairos.survival_model.get_feature_importance(sample_patient_data)
        
        assert isinstance(importance, dict)
        assert len(importance) > 0
        assert all(isinstance(v, (int, float)) for v in importance.values())
        assert all(v >= 0 for v in importance.values())


class TestConfig:
    """Test cases for configuration settings"""
    
    def test_config_values(self):
        """Test configuration values"""
        assert len(config.CANCER_SUBTYPES) == 8
        assert "BRCA" in config.CANCER_SUBTYPES
        assert "LUAD" in config.CANCER_SUBTYPES
        
        assert len(config.DRIVER_GENES) > 0
        assert "TP53" in config.DRIVER_GENES
        assert "KRAS" in config.DRIVER_GENES
        
        assert len(config.HALLMARK_PATHWAYS) == 50
        assert "HALLMARK_APOPTOSIS" in config.HALLMARK_PATHWAYS
        
        assert config.HIGH_RISK_THRESHOLD == 0.7
        assert config.UNCERTAINTY_MARGIN == 0.05
        assert config.MIN_CONFIDENCE == 0.6
        assert config.MISSING_DATA_THRESHOLD == 0.3
        assert config.MIN_COHORT_SIZE == 50
    
    def test_drug_categories(self):
        """Test drug category configurations"""
        assert len(config.CHEMOTHERAPY_DRUGS) > 0
        assert "Cisplatin" in config.CHEMOTHERAPY_DRUGS
        assert "Paclitaxel" in config.CHEMOTHERAPY_DRUGS
        
        assert len(config.IMMUNOTHERAPY_DRUGS) > 0
        assert "Pembrolizumab" in config.IMMUNOTHERAPY_DRUGS
        assert "Nivolumab" in config.IMMUNOTHERAPY_DRUGS
        
        assert len(config.TARGETED_DRUGS) > 0
        assert "Sotorasib" in config.TARGETED_DRUGS
        assert "Erlotinib" in config.TARGETED_DRUGS


if __name__ == "__main__":
    pytest.main([__file__])
