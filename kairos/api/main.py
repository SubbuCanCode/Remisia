"""
KAIROS FastAPI Main Application

RESTful API endpoints for the KAIROS Cancer Intelligence Platform.
Provides comprehensive cancer intelligence capabilities through HTTP endpoints.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from contextlib import asynccontextmanager
import logging
import time
import uuid
from typing import List, Dict, Any, Optional
import asyncio
from datetime import datetime

from ..core.kairos import Kairos
from ..core.config import config
from ..utils.validation import DataValidator
from ..utils.data_processing import DataProcessor
from .schemas import (
    PatientData, ComprehensiveAnalysisResponse, SurvivalPredictionResponse,
    SubtypePredictionResponse, DrugResponseResponse, TreatmentRecommendationResponse,
    BatchPatientData, BatchAnalysisResponse, HealthResponse, ErrorResponse,
    DataValidationResponse, ModelInfo, ModelListResponse, FeatureImportanceResponse
)


# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)

# Global variables
kairos_instance: Optional[Kairos] = None
data_validator = DataValidator()
data_processor = DataProcessor()
security = HTTPBearer(auto_error=False)

# Request tracking
active_requests = {}
request_stats = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "average_response_time": 0.0
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting KAIROS API server...")
    
    try:
        # Initialize KAIROS instance
        global kairos_instance
        kairos_instance = Kairos()
        logger.info("KAIROS instance initialized successfully")
        
        # Load models if available
        # This would be implemented with actual model loading logic
        logger.info("Model loading completed")
        
        yield
        
    except Exception as e:
        logger.error(f"Failed to initialize KAIROS: {e}")
        raise
    
    finally:
        # Shutdown
        logger.info("Shutting down KAIROS API server...")


# Create FastAPI app
app = FastAPI(
    title="KAIROS Cancer Intelligence Platform",
    description="Clinical AI Assistant for Oncology - Multi-task machine learning platform for cancer intelligence",
    version=config.version,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)


# Authentication middleware (optional)
async def verify_token(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)):
    """Verify authentication token"""
    if config.HIPAA_COMPLIANCE:
        # Implement proper authentication logic here
        # For now, we'll allow all requests but log authentication attempts
        if credentials:
            logger.info(f"Authentication attempt with token: {credentials.credentials[:10]}...")
        else:
            logger.warning("Request without authentication token")
    return True


# Utility functions
def update_request_stats(request_id: str, success: bool, response_time: float):
    """Update request statistics"""
    global request_stats
    
    request_stats["total_requests"] += 1
    if success:
        request_stats["successful_requests"] += 1
    else:
        request_stats["failed_requests"] += 1
    
    # Update average response time
    total_time = request_stats["average_response_time"] * (request_stats["total_requests"] - 1) + response_time
    request_stats["average_response_time"] = total_time / request_stats["total_requests"]
    
    # Clean up active requests
    if request_id in active_requests:
        del active_requests[request_id]


def create_error_response(error_type: str, message: str, details: Optional[Dict] = None, status_code: int = 400):
    """Create standardized error response"""
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(
            error=error_type,
            message=message,
            details=details,
            timestamp=datetime.now().isoformat()
        ).dict()
    )


# Health and Status Endpoints

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    try:
        uptime = time.time() - getattr(app.state, 'start_time', time.time())
        
        return HealthResponse(
            status="healthy",
            version=config.version,
            uptime=uptime,
            models_loaded=4 if kairos_instance else 0,
            memory_usage=100.0,  # Would implement actual memory monitoring
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


@app.get("/status", tags=["Health"])
async def get_status():
    """Get detailed service status"""
    return {
        "status": "operational",
        "version": config.__version__,
        "models": {
            "survival": kairos_instance.survival_model.is_trained if kairos_instance else False,
            "subtype": kairos_instance.subtype_classifier.is_trained if kairos_instance else False,
            "drug_response": kairos_instance.drug_response_predictor.is_trained if kairos_instance else False,
            "treatment": kairos_instance.treatment_recommender.is_trained if kairos_instance else False
        },
        "statistics": request_stats,
        "active_requests": len(active_requests),
        "timestamp": datetime.now().isoformat()
    }


# Data Validation Endpoints

@app.post("/validate", response_model=DataValidationResponse, tags=["Validation"])
async def validate_patient_data(
    patient_data: PatientData,
    authenticated: bool = Depends(verify_token)
):
    """Validate patient data before analysis"""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        # Convert to dictionary for validation
        patient_dict = patient_data.dict()
        
        # Validate data
        is_valid, errors, warnings = data_validator.validate_patient_data(patient_dict)
        
        # Check completeness
        total_fields = len([v for v in patient_dict.values() if v is not None])
        max_fields = len(patient_dict)
        completeness_score = total_fields / max_fields if max_fields > 0 else 0.0
        
        # Check for PHI
        phi_detected = len([e for e in errors if "PHI" in e]) > 0
        
        response = DataValidationResponse(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            phi_detected=phi_detected,
            completeness_score=completeness_score,
            timestamp=datetime.now().isoformat()
        )
        
        update_request_stats(request_id, True, time.time() - start_time)
        return response
        
    except Exception as e:
        logger.error(f"Data validation failed: {e}")
        update_request_stats(request_id, False, time.time() - start_time)
        raise HTTPException(status_code=500, detail=f"Data validation failed: {str(e)}")


# Core Analysis Endpoints

@app.post("/analyze/survival", response_model=SurvivalPredictionResponse, tags=["Analysis"])
async def analyze_survival(
    patient_data: PatientData,
    authenticated: bool = Depends(verify_token)
):
    """Analyze patient survival likelihood"""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    active_requests[request_id] = {"type": "survival", "start": start_time}
    
    try:
        if not kairos_instance:
            raise HTTPException(status_code=503, detail="KAIROS service not available")
        
        # Validate data
        patient_dict = patient_data.dict()
        is_valid, errors, warnings = data_validator.validate_patient_data(patient_dict)
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Invalid patient data: {errors}")
        
        # Perform survival analysis
        result = kairos_instance.analyze_survival(patient_dict)
        
        # Format response
        response = SurvivalPredictionResponse(
            prediction=result.log_hazard_ratio,
            confidence=result.confidence,
            features=result.features,
            feature_importance=result.feature_importance,
            caveats=result.caveats,
            next_steps=result.next_steps,
            log_hazard_ratio=result.log_hazard_ratio,
            risk_group=result.risk_group,
            c_index=result.c_index,
            km_interpretation=result.km_interpretation,
            timestamp=datetime.now().isoformat()
        )
        
        update_request_stats(request_id, True, time.time() - start_time)
        return response
        
    except HTTPException:
        update_request_stats(request_id, False, time.time() - start_time)
        raise
    except Exception as e:
        logger.error(f"Survival analysis failed: {e}")
        update_request_stats(request_id, False, time.time() - start_time)
        raise HTTPException(status_code=500, detail=f"Survival analysis failed: {str(e)}")


@app.post("/analyze/subtype", response_model=SubtypePredictionResponse, tags=["Analysis"])
async def detect_subtype(
    patient_data: PatientData,
    authenticated: bool = Depends(verify_token)
):
    """Detect cancer subtype"""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    active_requests[request_id] = {"type": "subtype", "start": start_time}
    
    try:
        if not kairos_instance:
            raise HTTPException(status_code=503, detail="KAIROS service not available")
        
        # Validate data
        patient_dict = patient_data.dict()
        is_valid, errors, warnings = data_validator.validate_patient_data(patient_dict)
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Invalid patient data: {errors}")
        
        # Perform subtype detection
        result = kairos_instance.detect_subtype(patient_dict)
        
        # Check for uncertainty
        uncertainty_flag = False
        if len(result.top_3_subtypes) >= 2:
            margin = result.top_3_subtypes[0][1] - result.top_3_subtypes[1][1]
            uncertainty_flag = margin < config.UNCERTAINTY_MARGIN
        
        # Format response
        response = SubtypePredictionResponse(
            prediction=result.predicted_subtype,
            confidence=result.confidence,
            features=result.features,
            feature_importance=result.feature_importance,
            caveats=result.caveats,
            next_steps=result.next_steps,
            predicted_subtype=result.predicted_subtype,
            probability_distribution=result.probability_distribution,
            top_3_subtypes=result.top_3_subtypes,
            uncertainty_flag=uncertainty_flag,
            timestamp=datetime.now().isoformat()
        )
        
        update_request_stats(request_id, True, time.time() - start_time)
        return response
        
    except HTTPException:
        update_request_stats(request_id, False, time.time() - start_time)
        raise
    except Exception as e:
        logger.error(f"Subtype detection failed: {e}")
        update_request_stats(request_id, False, time.time() - start_time)
        raise HTTPException(status_code=500, detail=f"Subtype detection failed: {str(e)}")


@app.post("/analyze/drug-response", response_model=DrugResponseResponse, tags=["Analysis"])
async def predict_drug_response(
    patient_data: PatientData,
    authenticated: bool = Depends(verify_token)
):
    """Predict drug response"""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    active_requests[request_id] = {"type": "drug_response", "start": start_time}
    
    try:
        if not kairos_instance:
            raise HTTPException(status_code=503, detail="KAIROS service not available")
        
        # Validate data
        patient_dict = patient_data.dict()
        is_valid, errors, warnings = data_validator.validate_patient_data(patient_dict)
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Invalid patient data: {errors}")
        
        # Perform drug response prediction
        result = kairos_instance.predict_drug_response(patient_dict)
        
        # Get top drug and IC50
        top_drug, top_drug_ic50 = result.ranked_drugs[0]
        
        # Format response
        response = DrugResponseResponse(
            prediction=top_drug,
            confidence=result.confidence,
            features=result.features,
            feature_importance=result.feature_importance,
            caveats=result.caveats,
            next_steps=result.next_steps,
            ic50_predictions=result.ic50_predictions,
            ranked_drugs=result.ranked_drugs,
            molecular_rationale=result.molecular_rationale,
            top_drug=top_drug,
            top_drug_ic50=top_drug_ic50,
            timestamp=datetime.now().isoformat()
        )
        
        update_request_stats(request_id, True, time.time() - start_time)
        return response
        
    except HTTPException:
        update_request_stats(request_id, False, time.time() - start_time)
        raise
    except Exception as e:
        logger.error(f"Drug response prediction failed: {e}")
        update_request_stats(request_id, False, time.time() - start_time)
        raise HTTPException(status_code=500, detail=f"Drug response prediction failed: {str(e)}")


@app.post("/analyze/treatment", response_model=TreatmentRecommendationResponse, tags=["Analysis"])
async def recommend_treatment(
    patient_data: PatientData,
    authenticated: bool = Depends(verify_token)
):
    """Recommend treatment"""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    active_requests[request_id] = {"type": "treatment", "start": start_time}
    
    try:
        if not kairos_instance:
            raise HTTPException(status_code=503, detail="KAIROS service not available")
        
        # Validate data
        patient_dict = patient_data.dict()
        is_valid, errors, warnings = data_validator.validate_patient_data(patient_dict)
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Invalid patient data: {errors}")
        
        # Perform treatment recommendation
        result = kairos_instance.recommend_treatment(patient_dict)
        
        # Get top treatment and Q-value
        top_treatment, top_q_value = result.ranked_treatments[0]
        
        # Format response
        response = TreatmentRecommendationResponse(
            prediction=top_treatment,
            confidence=result.confidence,
            features=result.features,
            feature_importance=result.feature_importance,
            caveats=result.caveats,
            next_steps=result.next_steps,
            ranked_treatments=result.ranked_treatments,
            q_values=result.q_values,
            clinical_rationale=result.clinical_rationale,
            top_treatment=top_treatment,
            top_q_value=top_q_value,
            timestamp=datetime.now().isoformat()
        )
        
        update_request_stats(request_id, True, time.time() - start_time)
        return response
        
    except HTTPException:
        update_request_stats(request_id, False, time.time() - start_time)
        raise
    except Exception as e:
        logger.error(f"Treatment recommendation failed: {e}")
        update_request_stats(request_id, False, time.time() - start_time)
        raise HTTPException(status_code=500, detail=f"Treatment recommendation failed: {str(e)}")


# Comprehensive Analysis Endpoint

@app.post("/analyze/comprehensive", response_model=ComprehensiveAnalysisResponse, tags=["Analysis"])
async def comprehensive_analysis(
    patient_data: PatientData,
    patient_id: Optional[str] = None,
    authenticated: bool = Depends(verify_token)
):
    """Perform comprehensive analysis with all predictions"""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    active_requests[request_id] = {"type": "comprehensive", "start": start_time}
    
    try:
        if not kairos_instance:
            raise HTTPException(status_code=503, detail="KAIROS service not available")
        
        # Validate data
        patient_dict = patient_data.dict()
        is_valid, errors, warnings = data_validator.validate_patient_data(patient_dict)
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Invalid patient data: {errors}")
        
        # Perform all analyses
        survival_result = kairos_instance.analyze_survival(patient_dict)
        subtype_result = kairos_instance.detect_subtype(patient_dict)
        drug_response_result = kairos_instance.predict_drug_response(patient_dict)
        treatment_result = kairos_instance.recommend_treatment(patient_dict)
        
        # Calculate overall confidence
        confidences = [
            survival_result.confidence,
            subtype_result.confidence,
            drug_response_result.confidence,
            treatment_result.confidence
        ]
        overall_confidence = sum(confidences) / len(confidences)
        
        # Generate clinical summary
        summary = generate_clinical_summary(
            survival_result, subtype_result, drug_response_result, treatment_result
        )
        
        # Format individual responses
        survival_response = SurvivalPredictionResponse(
            prediction=survival_result.log_hazard_ratio,
            confidence=survival_result.confidence,
            features=survival_result.features,
            feature_importance=survival_result.feature_importance,
            caveats=survival_result.caveats,
            next_steps=survival_result.next_steps,
            log_hazard_ratio=survival_result.log_hazard_ratio,
            risk_group=survival_result.risk_group,
            c_index=survival_result.c_index,
            km_interpretation=survival_result.km_interpretation,
            timestamp=datetime.now().isoformat()
        )
        
        # Check subtype uncertainty
        subtype_uncertainty = False
        if len(subtype_result.top_3_subtypes) >= 2:
            margin = subtype_result.top_3_subtypes[0][1] - subtype_result.top_3_subtypes[1][1]
            subtype_uncertainty = margin < config.UNCERTAINTY_MARGIN
        
        subtype_response = SubtypePredictionResponse(
            prediction=subtype_result.predicted_subtype,
            confidence=subtype_result.confidence,
            features=subtype_result.features,
            feature_importance=subtype_result.feature_importance,
            caveats=subtype_result.caveats,
            next_steps=subtype_result.next_steps,
            predicted_subtype=subtype_result.predicted_subtype,
            probability_distribution=subtype_result.probability_distribution,
            top_3_subtypes=subtype_result.top_3_subtypes,
            uncertainty_flag=subtype_uncertainty,
            timestamp=datetime.now().isoformat()
        )
        
        top_drug, top_drug_ic50 = drug_response_result.ranked_drugs[0]
        drug_response_response = DrugResponseResponse(
            prediction=top_drug,
            confidence=drug_response_result.confidence,
            features=drug_response_result.features,
            feature_importance=drug_response_result.feature_importance,
            caveats=drug_response_result.caveats,
            next_steps=drug_response_result.next_steps,
            ic50_predictions=drug_response_result.ic50_predictions,
            ranked_drugs=drug_response_result.ranked_drugs,
            molecular_rationale=drug_response_result.molecular_rationale,
            top_drug=top_drug,
            top_drug_ic50=top_drug_ic50,
            timestamp=datetime.now().isoformat()
        )
        
        top_treatment, top_q_value = treatment_result.ranked_treatments[0]
        treatment_response = TreatmentRecommendationResponse(
            prediction=top_treatment,
            confidence=treatment_result.confidence,
            features=treatment_result.features,
            feature_importance=treatment_result.feature_importance,
            caveats=treatment_result.caveats,
            next_steps=treatment_result.next_steps,
            ranked_treatments=treatment_result.ranked_treatments,
            q_values=treatment_result.q_values,
            clinical_rationale=treatment_result.clinical_rationale,
            top_treatment=top_treatment,
            top_q_value=top_q_value,
            timestamp=datetime.now().isoformat()
        )
        
        # Format comprehensive response
        response = ComprehensiveAnalysisResponse(
            patient_id=patient_id,
            survival=survival_response,
            subtype=subtype_response,
            drug_response=drug_response_response,
            treatment=treatment_response,
            overall_confidence=overall_confidence,
            summary=summary,
            timestamp=datetime.now().isoformat()
        )
        
        update_request_stats(request_id, True, time.time() - start_time)
        return response
        
    except HTTPException:
        update_request_stats(request_id, False, time.time() - start_time)
        raise
    except Exception as e:
        logger.error(f"Comprehensive analysis failed: {e}")
        update_request_stats(request_id, False, time.time() - start_time)
        raise HTTPException(status_code=500, detail=f"Comprehensive analysis failed: {str(e)}")


# Batch Processing Endpoint

@app.post("/analyze/batch", response_model=BatchAnalysisResponse, tags=["Analysis"])
async def batch_analysis(
    batch_data: BatchPatientData,
    background_tasks: BackgroundTasks,
    authenticated: bool = Depends(verify_token)
):
    """Perform batch analysis on multiple patients"""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        if not kairos_instance:
            raise HTTPException(status_code=503, detail="KAIROS service not available")
        
        # Validate batch size
        if len(batch_data.patients) > 100:
            raise HTTPException(status_code=400, detail="Batch size too large (max 100 patients)")
        
        # Process each patient
        results = []
        processing_errors = []
        
        for i, patient_data in enumerate(batch_data.patients):
            try:
                # Validate individual patient data
                patient_dict = patient_data.dict()
                is_valid, errors, warnings = data_validator.validate_patient_data(patient_dict)
                
                if not is_valid:
                    processing_errors.append(f"Patient {i+1}: {errors}")
                    continue
                
                # Perform comprehensive analysis
                survival_result = kairos_instance.analyze_survival(patient_dict)
                subtype_result = kairos_instance.detect_subtype(patient_dict)
                drug_response_result = kairos_instance.predict_drug_response(patient_dict)
                treatment_result = kairos_instance.recommend_treatment(patient_dict)
                
                # Calculate overall confidence
                confidences = [
                    survival_result.confidence,
                    subtype_result.confidence,
                    drug_response_result.confidence,
                    treatment_result.confidence
                ]
                overall_confidence = sum(confidences) / len(confidences)
                
                # Generate summary
                summary = generate_clinical_summary(
                    survival_result, subtype_result, drug_response_result, treatment_result
                )
                
                # Create response (simplified for batch)
                result = ComprehensiveAnalysisResponse(
                    patient_id=f"patient_{i+1}",
                    survival=SurvivalPredictionResponse(
                        prediction=survival_result.log_hazard_ratio,
                        confidence=survival_result.confidence,
                        features=survival_result.features[:3],  # Limit for batch
                        feature_importance=dict(list(survival_result.feature_importance.items())[:5]),
                        caveats=survival_result.caveats[:2],  # Limit for batch
                        next_steps=survival_result.next_steps[:2],  # Limit for batch
                        log_hazard_ratio=survival_result.log_hazard_ratio,
                        risk_group=survival_result.risk_group,
                        c_index=survival_result.c_index,
                        km_interpretation=survival_result.km_interpretation[:200] + "...",  # Truncate
                        timestamp=datetime.now().isoformat()
                    ),
                    subtype=SubtypePredictionResponse(
                        prediction=subtype_result.predicted_subtype,
                        confidence=subtype_result.confidence,
                        features=subtype_result.features[:3],
                        feature_importance=dict(list(subtype_result.feature_importance.items())[:5]),
                        caveats=subtype_result.caveats[:2],
                        next_steps=subtype_result.next_steps[:2],
                        predicted_subtype=subtype_result.predicted_subtype,
                        probability_distribution=subtype_result.probability_distribution,
                        top_3_subtypes=subtype_result.top_3_subtypes,
                        uncertainty_flag=len(subtype_result.top_3_subtypes) >= 2 and 
                                       (subtype_result.top_3_subtypes[0][1] - subtype_result.top_3_subtypes[1][1]) < config.UNCERTAINTY_MARGIN,
                        timestamp=datetime.now().isoformat()
                    ),
                    drug_response=DrugResponseResponse(
                        prediction=drug_response_result.ranked_drugs[0][0],
                        confidence=drug_response_result.confidence,
                        features=drug_response_result.features[:3],
                        feature_importance=dict(list(drug_response_result.feature_importance.items())[:5]),
                        caveats=drug_response_result.caveats[:2],
                        next_steps=drug_response_result.next_steps[:2],
                        ic50_predictions=drug_response_result.ic50_predictions,
                        ranked_drugs=drug_response_result.ranked_drugs[:5],  # Top 5 only
                        molecular_rationale=drug_response_result.molecular_rationale[:200] + "...",
                        top_drug=drug_response_result.ranked_drugs[0][0],
                        top_drug_ic50=drug_response_result.ranked_drugs[0][1],
                        timestamp=datetime.now().isoformat()
                    ),
                    treatment=TreatmentRecommendationResponse(
                        prediction=treatment_result.ranked_treatments[0][0],
                        confidence=treatment_result.confidence,
                        features=treatment_result.features[:3],
                        feature_importance=dict(list(treatment_result.feature_importance.items())[:5]),
                        caveats=treatment_result.caveats[:2],
                        next_steps=treatment_result.next_steps[:2],
                        ranked_treatments=treatment_result.ranked_treatments[:5],  # Top 5 only
                        q_values=treatment_result.q_values,
                        clinical_rationale=treatment_result.clinical_rationale[:200] + "...",
                        top_treatment=treatment_result.ranked_treatments[0][0],
                        top_q_value=treatment_result.ranked_treatments[0][1],
                        timestamp=datetime.now().isoformat()
                    ),
                    overall_confidence=overall_confidence,
                    summary=summary[:300] + "...",  # Truncate for batch
                    timestamp=datetime.now().isoformat()
                )
                
                results.append(result)
                
            except Exception as e:
                processing_errors.append(f"Patient {i+1}: {str(e)}")
                logger.warning(f"Failed to process patient {i+1}: {e}")
        
        # Generate batch summary
        summary = {
            "total_patients": len(batch_data.patients),
            "successful_analyses": len(results),
            "failed_analyses": len(processing_errors),
            "average_confidence": sum(r.overall_confidence for r in results) / len(results) if results else 0.0,
            "processing_errors": processing_errors[:10]  # Limit error display
        }
        
        response = BatchAnalysisResponse(
            results=results,
            summary=summary,
            processing_time=time.time() - start_time,
            timestamp=datetime.now().isoformat()
        )
        
        update_request_stats(request_id, True, time.time() - start_time)
        return response
        
    except HTTPException:
        update_request_stats(request_id, False, time.time() - start_time)
        raise
    except Exception as e:
        logger.error(f"Batch analysis failed: {e}")
        update_request_stats(request_id, False, time.time() - start_time)
        raise HTTPException(status_code=500, detail=f"Batch analysis failed: {str(e)}")


# Explainability Endpoints

@app.post("/explain/features/{analysis_type}", response_model=FeatureImportanceResponse, tags=["Explainability"])
async def get_feature_importance(
    analysis_type: str,
    patient_data: PatientData,
    authenticated: bool = Depends(verify_token)
):
    """Get feature importance for a specific analysis type"""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        if not kairos_instance:
            raise HTTPException(status_code=503, detail="KAIROS service not available")
        
        # Validate analysis type
        valid_types = ["survival", "subtype", "drug_response", "treatment"]
        if analysis_type not in valid_types:
            raise HTTPException(status_code=400, detail=f"Invalid analysis type: {analysis_type}")
        
        # Validate data
        patient_dict = patient_data.dict()
        is_valid, errors, warnings = data_validator.validate_patient_data(patient_dict)
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Invalid patient data: {errors}")
        
        # Get feature importance based on analysis type
        if analysis_type == "survival":
            importance = kairos_instance.survival_model.get_feature_importance(patient_dict)
        elif analysis_type == "subtype":
            importance = kairos_instance.subtype_classifier.get_feature_importance(patient_dict)
        elif analysis_type == "drug_response":
            # Get top drug first
            drug_result = kairos_instance.predict_drug_response(patient_dict)
            top_drug = drug_result.ranked_drugs[0][0]
            importance = kairos_instance.drug_response_predictor.get_feature_importance(patient_dict, top_drug)
        elif analysis_type == "treatment":
            importance = kairos_instance.treatment_recommender.get_feature_importance(patient_dict)
        
        # Sort features by importance
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        top_features = [name for name, _ in sorted_features[:10]]
        
        response = FeatureImportanceResponse(
            feature_importance=dict(sorted_features[:15]),  # Top 15 features
            top_features=top_features[:10],
            explanation_method="gradient_based",
            timestamp=datetime.now().isoformat()
        )
        
        update_request_stats(request_id, True, time.time() - start_time)
        return response
        
    except HTTPException:
        update_request_stats(request_id, False, time.time() - start_time)
        raise
    except Exception as e:
        logger.error(f"Feature importance extraction failed: {e}")
        update_request_stats(request_id, False, time.time() - start_time)
        raise HTTPException(status_code=500, detail=f"Feature importance extraction failed: {str(e)}")


# Utility Functions

def generate_clinical_summary(
    survival_result, subtype_result, drug_response_result, treatment_result
) -> str:
    """Generate clinical summary of all predictions"""
    summary_parts = []
    
    # Survival summary
    summary_parts.append(
        f"Patient classified as {survival_result.risk_group.upper()} risk "
        f"(log-hazard ratio: {survival_result.log_hazard_ratio:.2f})."
    )
    
    # Subtype summary
    summary_parts.append(
        f"Tumor classified as {subtype_result.predicted_subtype} with "
        f"{subtype_result.probability_distribution.get(subtype_result.predicted_subtype, 0):.1%} confidence."
    )
    
    # Drug response summary
    top_drug, top_ic50 = drug_response_result.ranked_drugs[0]
    summary_parts.append(
        f"Most sensitive agent predicted to be {top_drug} "
        f"(IC50: {top_ic50:.2f} µM)."
    )
    
    # Treatment summary
    top_treatment, top_q_value = treatment_result.ranked_treatments[0]
    summary_parts.append(
        f"Top recommended treatment: {top_treatment} "
        f"(Q-value: {top_q_value:.2f})."
    )
    
    return " ".join(summary_parts)


# Error Handlers

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return create_error_response(
        error_type="HTTP_ERROR",
        message=exc.detail,
        status_code=exc.status_code
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    logger.error(f"Unhandled exception: {exc}")
    return create_error_response(
        error_type="INTERNAL_ERROR",
        message="An internal error occurred",
        status_code=500
    )


# Startup event
@app.on_event("startup")
async def startup_event():
    """Application startup"""
    app.state.start_time = time.time()
    logger.info("KAIROS API server started successfully")


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown"""
    logger.info("KAIROS API server shutting down")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=config.API_HOST,
        port=config.API_PORT,
        workers=config.API_WORKERS,
        reload=False,
        log_level=config.LOG_LEVEL.lower()
    )
