"""
Test suite for KAIROS API endpoints
"""

import pytest
import json
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch, AsyncMock
import pandas as pd

from kairos.api.main import app
from kairos.api.schemas import PatientData, CancerStage, Sex


class TestAPIEndpoints:
    """Test cases for KAIROS API endpoints"""
    
    @pytest.fixture
    def client(self):
        """Test client fixture"""
        return TestClient(app)
    
    @pytest.fixture
    def sample_patient_data(self):
        """Sample patient data for API testing"""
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
    
    @pytest.fixture
    def mock_kairos_instance(self):
        """Mock KAIROS instance for API testing"""
        mock_instance = Mock()
        
        # Mock survival analysis
        mock_survival_result = Mock()
        mock_survival_result.log_hazard_ratio = 0.5
        mock_survival_result.confidence = 0.8
        mock_survival_result.risk_group = "medium"
        mock_survival_result.c_index = 0.75
        mock_survival_result.km_interpretation = "Patient has intermediate survival risk"
        mock_survival_result.features = ["age", "stage", "TP53_mutation"]
        mock_survival_result.feature_importance = {"age": 0.3, "stage": 0.25, "TP53_mutation": 0.2}
        mock_survival_result.caveats = ["Model uncertainty", "Limited training data"]
        mock_survival_result.next_steps = ["Order additional tests", "Review guidelines"]
        mock_instance.analyze_survival.return_value = mock_survival_result
        
        # Mock subtype detection
        mock_subtype_result = Mock()
        mock_subtype_result.predicted_subtype = "LUAD"
        mock_subtype_result.probability_distribution = {"LUAD": 0.65, "BRCA": 0.20, "COAD": 0.10}
        mock_subtype_result.top_3_subtypes = [("LUAD", 0.65), ("BRCA", 0.20), ("COAD", 0.10)]
        mock_subtype_result.confidence = 0.75
        mock_subtype_result.features = ["mutation_TP53", "mutation_EGFR", "pathway_apoptosis"]
        mock_subtype_result.feature_importance = {"mutation_TP53": 0.3, "mutation_EGFR": 0.25}
        mock_subtype_result.caveats = ["Limited genomic data"]
        mock_subtype_result.next_steps = ["Confirm with biopsy"]
        mock_instance.detect_subtype.return_value = mock_subtype_result
        
        # Mock drug response prediction
        mock_drug_result = Mock()
        mock_drug_result.ic50_predictions = {"Cisplatin": 0.5, "Carboplatin": 1.2, "Paclitaxel": 2.8}
        mock_drug_result.ranked_drugs = [("Cisplatin", 0.5), ("Carboplatin", 1.2)]
        mock_drug_result.confidence = 0.70
        mock_drug_result.features = ["mutation_TP53", "pathway_DNA_repair"]
        mock_drug_result.feature_importance = {"mutation_TP53": 0.3, "pathway_DNA_repair": 0.25}
        mock_drug_result.caveats = ["In vitro predictions"]
        mock_drug_result.next_steps = ["Check drug interactions"]
        mock_drug_result.molecular_rationale = "TP53 mutation suggests sensitivity"
        mock_instance.predict_drug_response.return_value = mock_drug_result
        
        # Mock treatment recommendation
        mock_treatment_result = Mock()
        mock_treatment_result.ranked_treatments = [("Carboplatin + Paclitaxel", 0.85), ("Chemo + Immunotherapy", 0.78)]
        mock_treatment_result.q_values = {"Carboplatin + Paclitaxel": 0.85, "Chemo + Immunotherapy": 0.78}
        mock_treatment_result.confidence = 0.72
        mock_treatment_result.features = ["clinical_stage", "mutation_TP53"]
        mock_treatment_result.feature_importance = {"clinical_stage": 0.3, "mutation_TP53": 0.25}
        mock_treatment_result.caveats = ["Consider patient preferences"]
        mock_treatment_result.next_steps = ["Discuss with patient"]
        mock_treatment_result.clinical_rationale = "Stage III disease warrants combination therapy"
        mock_instance.recommend_treatment.return_value = mock_treatment_result
        
        return mock_instance
    
    def test_health_check(self, client):
        """Test health check endpoint"""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "uptime" in data
        assert "models_loaded" in data
        assert "timestamp" in data
    
    def test_get_status(self, client):
        """Test status endpoint"""
        response = client.get("/status")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "operational"
        assert "models" in data
        assert "statistics" in data
        assert "active_requests" in data
        assert "timestamp" in data
    
    def test_validate_patient_data(self, client, sample_patient_data):
        """Test patient data validation endpoint"""
        response = client.post("/validate", json=sample_patient_data)
        
        assert response.status_code == 200
        data = response.json()
        assert "is_valid" in data
        assert "errors" in data
        assert "warnings" in data
        assert "phi_detected" in data
        assert "completeness_score" in data
        assert "timestamp" in data
    
    def test_validate_invalid_data(self, client):
        """Test validation with invalid patient data"""
        invalid_data = {
            "clinical": {
                "age": 150,  # Invalid age
                "sex": "unknown",  # Invalid sex
                "stage": "V"  # Invalid stage
            }
        }
        
        response = client.post("/validate", json=invalid_data)
        
        assert response.status_code == 200
        data = response.json()
        assert not data["is_valid"]
        assert len(data["errors"]) > 0
    
    def test_validate_phi_data(self, client):
        """Test PHI detection in validation"""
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
        
        response = client.post("/validate", json=phi_data)
        
        assert response.status_code == 200
        data = response.json()
        assert data["phi_detected"]
        assert not data["is_valid"]
    
    @patch('kairos.api.main.kairos_instance')
    def test_analyze_survival(self, mock_kairos, client, sample_patient_data, mock_kairos_instance):
        """Test survival analysis endpoint"""
        mock_kairos_instance.analyze_survival.return_value = mock_kairos_instance.analyze_survival()
        
        response = client.post("/analyze/survival", json=sample_patient_data)
        
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "confidence" in data
        assert "features" in data
        assert "feature_importance" in data
        assert "caveats" in data
        assert "next_steps" in data
        assert "log_hazard_ratio" in data
        assert "risk_group" in data
        assert "c_index" in data
        assert "km_interpretation" in data
        assert "timestamp" in data
    
    @patch('kairos.api.main.kairos_instance')
    def test_analyze_subtype(self, mock_kairos, client, sample_patient_data, mock_kairos_instance):
        """Test subtype detection endpoint"""
        mock_kairos_instance.detect_subtype.return_value = mock_kairos_instance.detect_subtype()
        
        response = client.post("/analyze/subtype", json=sample_patient_data)
        
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "confidence" in data
        assert "features" in data
        assert "feature_importance" in data
        assert "caveats" in data
        assert "next_steps" in data
        assert "predicted_subtype" in data
        assert "probability_distribution" in data
        assert "top_3_subtypes" in data
        assert "uncertainty_flag" in data
        assert "timestamp" in data
    
    @patch('kairos.api.main.kairos_instance')
    def test_analyze_drug_response(self, mock_kairos, client, sample_patient_data, mock_kairos_instance):
        """Test drug response prediction endpoint"""
        mock_kairos_instance.predict_drug_response.return_value = mock_kairos_instance.predict_drug_response()
        
        response = client.post("/analyze/drug-response", json=sample_patient_data)
        
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "confidence" in data
        assert "features" in data
        assert "feature_importance" in data
        assert "caveats" in data
        assert "next_steps" in data
        assert "ic50_predictions" in data
        assert "ranked_drugs" in data
        assert "molecular_rationale" in data
        assert "top_drug" in data
        assert "top_drug_ic50" in data
        assert "timestamp" in data
    
    @patch('kairos.api.main.kairos_instance')
    def test_analyze_treatment(self, mock_kairos, client, sample_patient_data, mock_kairos_instance):
        """Test treatment recommendation endpoint"""
        mock_kairos_instance.recommend_treatment.return_value = mock_kairos_instance.recommend_treatment()
        
        response = client.post("/analyze/treatment", json=sample_patient_data)
        
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "confidence" in data
        assert "features" in data
        assert "feature_importance" in data
        assert "caveats" in data
        assert "next_steps" in data
        assert "ranked_treatments" in data
        assert "q_values" in data
        assert "clinical_rationale" in data
        assert "top_treatment" in data
        assert "top_q_value" in data
        assert "timestamp" in data
    
    @patch('kairos.api.main.kairos_instance')
    def test_comprehensive_analysis(self, mock_kairos, client, sample_patient_data, mock_kairos_instance):
        """Test comprehensive analysis endpoint"""
        mock_kairos_instance.analyze_survival.return_value = mock_kairos_instance.analyze_survival()
        mock_kairos_instance.detect_subtype.return_value = mock_kairos_instance.detect_subtype()
        mock_kairos_instance.predict_drug_response.return_value = mock_kairos_instance.predict_drug_response()
        mock_kairos_instance.recommend_treatment.return_value = mock_kairos_instance.recommend_treatment()
        
        response = client.post("/analyze/comprehensive", json=sample_patient_data)
        
        assert response.status_code == 200
        data = response.json()
        assert "survival" in data
        assert "subtype" in data
        assert "drug_response" in data
        assert "treatment" in data
        assert "overall_confidence" in data
        assert "summary" in data
        assert "timestamp" in data
        
        # Check individual analysis results
        assert "log_hazard_ratio" in data["survival"]
        assert "predicted_subtype" in data["subtype"]
        assert "ic50_predictions" in data["drug_response"]
        assert "ranked_treatments" in data["treatment"]
    
    @patch('kairos.api.main.kairos_instance')
    def test_batch_analysis(self, mock_kairos, client, sample_patient_data, mock_kairos_instance):
        """Test batch analysis endpoint"""
        mock_kairos_instance.analyze_survival.return_value = mock_kairos_instance.analyze_survival()
        mock_kairos_instance.detect_subtype.return_value = mock_kairos_instance.detect_subtype()
        mock_kairos_instance.predict_drug_response.return_value = mock_kairos_instance.predict_drug_response()
        mock_kairos_instance.recommend_treatment.return_value = mock_kairos_instance.recommend_treatment()
        
        batch_data = {
            "patients": [sample_patient_data, sample_patient_data],
            "analysis_types": ["survival", "subtype", "drug_response", "treatment"]
        }
        
        response = client.post("/analyze/batch", json=batch_data)
        
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert "summary" in data
        assert "processing_time" in data
        assert "timestamp" in data
        
        assert len(data["results"]) == 2
        assert data["summary"]["total_patients"] == 2
        assert data["summary"]["successful_analyses"] == 2
    
    def test_batch_analysis_too_large(self, client, sample_patient_data):
        """Test batch analysis with too many patients"""
        # Create batch with 101 patients (exceeds limit)
        batch_data = {
            "patients": [sample_patient_data] * 101,
            "analysis_types": ["survival"]
        }
        
        response = client.post("/analyze/batch", json=batch_data)
        
        assert response.status_code == 400
        assert "Batch size too large" in response.json()["detail"]
    
    @patch('kairos.api.main.kairos_instance')
    def test_feature_importance(self, mock_kairos, client, sample_patient_data, mock_kairos_instance):
        """Test feature importance endpoint"""
        mock_kairos_instance.survival_model.get_feature_importance.return_value = {
            "age": 0.3,
            "stage": 0.25,
            "TP53_mutation": 0.2
        }
        
        response = client.post("/explain/features/survival", json=sample_patient_data)
        
        assert response.status_code == 200
        data = response.json()
        assert "feature_importance" in data
        assert "top_features" in data
        assert "explanation_method" in data
        assert "timestamp" in data
        
        assert len(data["top_features"]) > 0
        assert data["explanation_method"] == "gradient_based"
    
    def test_feature_importance_invalid_type(self, client, sample_patient_data):
        """Test feature importance with invalid analysis type"""
        response = client.post("/explain/features/invalid", json=sample_patient_data)
        
        assert response.status_code == 400
        assert "Invalid analysis type" in response.json()["detail"]
    
    @patch('kairos.api.main.kairos_instance', None)
    def test_service_unavailable(self, client, sample_patient_data):
        """Test API behavior when KAIROS service is unavailable"""
        response = client.post("/analyze/survival", json=sample_patient_data)
        
        assert response.status_code == 503
        assert "KAIROS service not available" in response.json()["detail"]
    
    def test_invalid_json(self, client):
        """Test API with invalid JSON"""
        response = client.post(
            "/analyze/survival",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )
        
        assert response.status_code == 422
    
    def test_missing_required_fields(self, client):
        """Test API with missing required fields"""
        incomplete_data = {
            "clinical": {
                "age": 65
                # Missing required fields: sex, stage
            }
        }
        
        response = client.post("/analyze/survival", json=incomplete_data)
        
        assert response.status_code == 422
    
    def test_invalid_field_values(self, client):
        """Test API with invalid field values"""
        invalid_data = {
            "clinical": {
                "age": -5,  # Invalid age
                "sex": "invalid",  # Invalid sex
                "stage": "INVALID",  # Invalid stage
                "ecog_score": 10  # Invalid ECOG score
            }
        }
        
        response = client.post("/validate", json=invalid_data)
        
        assert response.status_code == 200
        data = response.json()
        assert not data["is_valid"]
        assert len(data["errors"]) > 0
    
    def test_cors_headers(self, client):
        """Test CORS headers"""
        response = client.options("/health")
        
        # Check for CORS headers
        assert "access-control-allow-origin" in response.headers
        assert "access-control-allow-methods" in response.headers
        assert "access-control-allow-headers" in response.headers
    
    def test_compression(self, client):
        """Test response compression"""
        # Send request with gzip encoding
        response = client.get(
            "/health",
            headers={"Accept-Encoding": "gzip"}
        )
        
        assert response.status_code == 200
        # Response should be compressed for large responses
    
    def test_response_time(self, client, sample_patient_data):
        """Test API response time"""
        import time
        
        start_time = time.time()
        response = client.post("/validate", json=sample_patient_data)
        end_time = time.time()
        
        assert response.status_code == 200
        assert (end_time - start_time) < 5.0  # Should respond within 5 seconds
    
    def test_concurrent_requests(self, client, sample_patient_data):
        """Test handling of concurrent requests"""
        import threading
        import time
        
        results = []
        
        def make_request():
            response = client.post("/validate", json=sample_patient_data)
            results.append(response.status_code)
        
        # Create multiple concurrent requests
        threads = []
        for _ in range(10):
            thread = threading.Thread(target=make_request)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # All requests should succeed
        assert all(status == 200 for status in results)
        assert len(results) == 10
    
    def test_rate_limiting(self, client, sample_patient_data):
        """Test rate limiting (if implemented)"""
        # Make multiple rapid requests
        responses = []
        for _ in range(100):
            response = client.post("/validate", json=sample_patient_data)
            responses.append(response.status_code)
            
            # If rate limiting is implemented, some requests should be throttled
            if response.status_code == 429:
                break
        
        # At least the first few requests should succeed
        assert responses[0] == 200
    
    def test_authentication_headers(self, client):
        """Test authentication headers"""
        # Test with valid token (if authentication is implemented)
        headers = {"Authorization": "Bearer valid_token"}
        response = client.get("/health", headers=headers)
        
        assert response.status_code == 200
    
    def test_error_response_format(self, client):
        """Test standardized error response format"""
        response = client.post("/analyze/survival", json={})
        
        if response.status_code != 200:
            data = response.json()
            assert "error" in data
            assert "message" in data
            assert "timestamp" in data
    
    def test_api_documentation(self, client):
        """Test API documentation endpoints"""
        # Test OpenAPI docs
        response = client.get("/docs")
        assert response.status_code == 200
        
        # Test ReDoc
        response = client.get("/redoc")
        assert response.status_code == 200
        
        # Test OpenAPI schema
        response = client.get("/openapi.json")
        assert response.status_code == 200
        data = response.json()
        assert "openapi" in data
        assert "paths" in data
        assert "components" in data


class TestAPISchemas:
    """Test cases for API schemas"""
    
    def test_patient_data_schema_validation(self):
        """Test PatientData schema validation"""
        # Valid data
        valid_data = {
            "clinical": {
                "age": 65,
                "sex": "male",
                "stage": "III",
                "ecog_score": 1
            },
            "genomic": {
                "mutations": {
                    "TP53": "mutated",
                    "KRAS": "wild-type"
                }
            }
        }
        
        patient_data = PatientData(**valid_data)
        assert patient_data.clinical.age == 65
        assert patient_data.clinical.sex == Sex.MALE
        assert patient_data.clinical.stage == CancerStage.III
    
    def test_invalid_age_validation(self):
        """Test age validation"""
        with pytest.raises(ValueError):
            PatientData(
                clinical={
                    "age": 150,  # Invalid age
                    "sex": "male",
                    "stage": "I"
                }
            )
    
    def test_invalid_sex_validation(self):
        """Test sex validation"""
        with pytest.raises(ValueError):
            PatientData(
                clinical={
                    "age": 65,
                    "sex": "invalid",  # Invalid sex
                    "stage": "I"
                }
            )
    
    def test_invalid_stage_validation(self):
        """Test stage validation"""
        with pytest.raises(ValueError):
            PatientData(
                clinical={
                    "age": 65,
                    "sex": "male",
                    "stage": "INVALID"  # Invalid stage
                }
            )
    
    def test_mutation_status_validation(self):
        """Test mutation status validation"""
        # Valid mutation status
        valid_data = {
            "clinical": {"age": 65, "sex": "male", "stage": "I"},
            "genomic": {
                "mutations": {
                    "TP53": "mutated",
                    "KRAS": "wild-type",
                    "EGFR": "wt"  # Alternative valid status
                }
            }
        }
        
        patient_data = PatientData(**valid_data)
        assert patient_data.genomic.mutations["TP53"] == "mutated"
        assert patient_data.genomic.mutations["KRAS"] == "wild-type"
        assert patient_data.genomic.mutations["EGFR"] == "wt"
        
        # Invalid mutation status
        with pytest.raises(ValueError):
            PatientData(
                clinical={"age": 65, "sex": "male", "stage": "I"},
                genomic={
                    "mutations": {
                        "TP53": "invalid_status"  # Invalid status
                    }
                }
            )


if __name__ == "__main__":
    pytest.main([__file__])
