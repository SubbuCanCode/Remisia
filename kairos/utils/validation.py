"""
Data validation utilities for KAIROS

Provides comprehensive data validation and quality checks for all
KAIROS models to ensure data integrity and HIPAA compliance.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import re
from datetime import datetime, date
import hashlib

from ..core.config import config


class DataValidator:
    """
    Data validation utilities for KAIROS
    
    Ensures data quality, integrity, and HIPAA compliance for all
    patient data used in KAIROS models.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Validation rules
        self.validation_rules = self._initialize_validation_rules()
        
        # HIPAA compliance patterns
        self.phi_patterns = self._initialize_phi_patterns()
    
    def _initialize_validation_rules(self) -> Dict[str, Dict]:
        """Initialize validation rules for different data types"""
        return {
            "clinical": {
                "age": {"min": 0, "max": 120, "type": int},
                "sex": {"allowed": ["male", "female", "M", "F"], "type": str},
                "stage": {"allowed": ["I", "IA", "IB", "II", "IIA", "IIB", "III", "IIIA", "IIIB", "IIIC", "IV"], "type": str},
                "ecog_score": {"min": 0, "max": 4, "type": (int, float)},
                "tumor_size": {"min": 0, "max": 50, "type": (int, float)},
                "lymph_nodes": {"min": 0, "max": 50, "type": int},
                "metastatic_sites": {"min": 0, "max": 10, "type": int},
                "performance_status": {"min": 0, "max": 100, "type": (int, float)},
                "weight_loss": {"min": 0, "max": 50, "type": (int, float)},
                "comorbidities": {"min": 0, "max": 10, "type": int},
                "family_history": {"min": 0, "max": 1, "type": int},
                "smoking_status": {"min": 0, "max": 2, "type": int}
            },
            "laboratory": {
                "hemoglobin": {"min": 0, "max": 20, "type": (int, float)},
                "white_blood_count": {"min": 0, "max": 100, "type": (int, float)},
                "platelet_count": {"min": 0, "max": 1000, "type": (int, float)},
                "creatinine": {"min": 0, "max": 10, "type": (int, float)}
            },
            "genomic": {
                "mutations": {"type": dict, "allowed_genes": config.DRIVER_GENES},
                "cnv": {"type": dict, "allowed_genes": config.DRIVER_GENES},
                "pathway_scores": {"type": dict, "allowed_pathways": config.HALLMARK_PATHWAYS}
            },
            "survival": {
                "time": {"min": 0, "max": 3650, "type": (int, float)},  # Max 10 years
                "event": {"min": 0, "max": 1, "type": int}
            },
            "drug_response": {
                "ic50": {"min": 0.001, "max": 1000, "type": (int, float)},
                "drug_name": {"type": str, "allowed": config.CHEMOTHERAPY_DRUGS + config.IMMUNOTHERAPY_DRUGS + config.TARGETED_DRUGS}
            },
            "treatment": {
                "treatment": {"type": str},
                "outcome": {"min": 0, "max": 1, "type": (int, float)}
            }
        }
    
    def _initialize_phi_patterns(self) -> List[Dict[str, str]]:
        """Initialize patterns for detecting Protected Health Information (PHI)"""
        return [
            {"name": "ssn", "pattern": r"\b\d{3}-\d{2}-\d{4}\b", "description": "Social Security Number"},
            {"name": "phone", "pattern": r"\b\d{3}-\d{3}-\d{4}\b", "description": "Phone Number"},
            {"name": "email", "pattern": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "description": "Email Address"},
            {"name": "mrn", "pattern": r"\b(MRN|Medical Record #|Patient ID)[:\s]*\d+\b", "description": "Medical Record Number"},
            {"name": "name", "pattern": r"\b(Mr|Mrs|Ms|Dr)\.?\s+[A-Z][a-z]+\s+[A-Z][a-z]+\b", "description": "Full Name"},
            {"name": "address", "pattern": r"\d+\s+[A-Z][a-z]+\s+(St|Ave|Rd|Dr|Blvd)\b", "description": "Street Address"},
            {"name": "date", "pattern": r"\b(0[1-9]|1[0-2])/(0[1-9]|[12][0-9]|3[01])/(\d{2}|\d{4})\b", "description": "Date (MM/DD/YYYY)"},
            {"name": "dob", "pattern": r"\b(DOB|Date of Birth|Birth Date)[:\s]*\d{1,2}/\d{1,2}/\d{2,4}\b", "description": "Date of Birth"}
        ]
    
    def validate_patient_data(
        self,
        patient_data: Dict[str, Any],
        strict_mode: bool = False
    ) -> Tuple[bool, List[str], List[str]]:
        """
        Validate patient data against all validation rules
        
        Args:
            patient_data: Patient data dictionary
            strict_mode: Whether to raise exceptions for validation errors
            
        Returns:
            Tuple of (is_valid, errors, warnings)
        """
        errors = []
        warnings = []
        
        # Check for PHI
        phi_issues = self._check_phi_compliance(patient_data)
        if phi_issues:
            errors.extend(phi_issues)
        
        # Validate clinical data
        clinical_errors, clinical_warnings = self._validate_clinical_data(patient_data)
        errors.extend(clinical_errors)
        warnings.extend(clinical_warnings)
        
        # Validate laboratory data
        lab_errors, lab_warnings = self._validate_laboratory_data(patient_data)
        errors.extend(lab_errors)
        warnings.extend(lab_warnings)
        
        # Validate genomic data
        genomic_errors, genomic_warnings = self._validate_genomic_data(patient_data)
        errors.extend(genomic_errors)
        warnings.extend(genomic_warnings)
        
        # Check data completeness
        completeness_issues = self._check_data_completeness(patient_data)
        warnings.extend(completeness_issues)
        
        is_valid = len(errors) == 0
        
        if strict_mode and not is_valid:
            raise ValueError(f"Patient data validation failed: {errors}")
        
        self.logger.info(f"Patient data validation: {'PASSED' if is_valid else 'FAILED'} - Errors: {len(errors)}, Warnings: {len(warnings)}")
        
        return is_valid, errors, warnings
    
    def validate_survival_data(
        self,
        data: pd.DataFrame,
        time_col: str = "time",
        event_col: str = "event"
    ) -> Tuple[bool, List[str], List[str]]:
        """
        Validate survival analysis data
        
        Args:
            data: DataFrame with survival data
            time_col: Column name for survival times
            event_col: Column name for event indicators
            
        Returns:
            Tuple of (is_valid, errors, warnings)
        """
        errors = []
        warnings = []
        
        # Check required columns
        if time_col not in data.columns:
            errors.append(f"Required column '{time_col}' not found")
        if event_col not in data.columns:
            errors.append(f"Required column '{event_col}' not found")
        
        if errors:
            return False, errors, warnings
        
        # Validate time values
        time_values = data[time_col]
        time_rule = self.validation_rules["survival"]["time"]
        
        if not self._check_type(time_values, time_rule["type"]):
            errors.append(f"Column '{time_col}' contains invalid data types")
        
        invalid_times = time_values[(time_values < time_rule["min"]) | (time_values > time_rule["max"])]
        if len(invalid_times) > 0:
            errors.append(f"Column '{time_col}' contains {len(invalid_times)} invalid values outside range [{time_rule['min']}, {time_rule['max']}]")
        
        # Validate event values
        event_values = data[event_col]
        event_rule = self.validation_rules["survival"]["event"]
        
        if not self._check_type(event_values, event_rule["type"]):
            errors.append(f"Column '{event_col}' contains invalid data types")
        
        invalid_events = event_values[(event_values < event_rule["min"]) | (event_values > event_rule["max"])]
        if len(invalid_events) > 0:
            errors.append(f"Column '{event_col}' contains {len(invalid_events)} invalid values outside range [{event_rule['min']}, {event_rule['max']}]")
        
        # Check for censoring distribution
        event_rate = event_values.mean()
        if event_rate < 0.1:
            warnings.append(f"Very low event rate ({event_rate:.2%}) may affect model performance")
        elif event_rate > 0.9:
            warnings.append(f"Very high event rate ({event_rate:.2%}) may affect model performance")
        
        # Check for missing values
        missing_time = time_values.isna().sum()
        missing_event = event_values.isna().sum()
        
        if missing_time > 0:
            errors.append(f"Column '{time_col}' has {missing_time} missing values")
        if missing_event > 0:
            errors.append(f"Column '{event_col}' has {missing_event} missing values")
        
        is_valid = len(errors) == 0
        
        self.logger.info(f"Survival data validation: {'PASSED' if is_valid else 'FAILED'} - Errors: {len(errors)}, Warnings: {len(warnings)}")
        
        return is_valid, errors, warnings
    
    def validate_subtype_data(
        self,
        data: pd.DataFrame,
        target_col: str = "subtype"
    ) -> Tuple[bool, List[str], List[str]]:
        """
        Validate cancer subtype classification data
        
        Args:
            data: DataFrame with subtype data
            target_col: Column name for cancer subtypes
            
        Returns:
            Tuple of (is_valid, errors, warnings)
        """
        errors = []
        warnings = []
        
        # Check required column
        if target_col not in data.columns:
            errors.append(f"Required column '{target_col}' not found")
            return False, errors, warnings
        
        # Validate subtype values
        subtype_values = data[target_col]
        unique_subtypes = subtype_values.unique()
        
        # Check for invalid subtypes
        valid_subtypes = config.CANCER_SUBTYPES
        invalid_subtypes = [s for s in unique_subtypes if s not in valid_subtypes]
        
        if invalid_subtypes:
            errors.append(f"Invalid subtypes found: {invalid_subtypes}")
        
        # Check class distribution
        subtype_counts = subtype_values.value_counts()
        min_class_size = subtype_counts.min()
        
        if min_class_size < config.MIN_COHORT_SIZE:
            warnings.append(f"Small class size ({min_class_size}) for subtype '{subtype_counts.idxmin()}' may affect model performance")
        
        # Check for missing values
        missing_subtypes = subtype_values.isna().sum()
        if missing_subtypes > 0:
            errors.append(f"Column '{target_col}' has {missing_subtypes} missing values")
        
        # Check for class imbalance
        max_class_size = subtype_counts.max()
        imbalance_ratio = max_class_size / min_class_size
        
        if imbalance_ratio > 10:
            warnings.append(f"High class imbalance (ratio: {imbalance_ratio:.1f}:1) may affect model performance")
        
        is_valid = len(errors) == 0
        
        self.logger.info(f"Subtype data validation: {'PASSED' if is_valid else 'FAILED'} - Errors: {len(errors)}, Warnings: {len(warnings)}")
        
        return is_valid, errors, warnings
    
    def validate_drug_response_data(
        self,
        data: pd.DataFrame,
        drug_col: str = "drug_name",
        ic50_col: str = "ic50"
    ) -> Tuple[bool, List[str], List[str]]:
        """
        Validate drug response prediction data
        
        Args:
            data: DataFrame with drug response data
            drug_col: Column name for drug names
            ic50_col: Column name for IC50 values
            
        Returns:
            Tuple of (is_valid, errors, warnings)
        """
        errors = []
        warnings = []
        
        # Check required columns
        if drug_col not in data.columns:
            errors.append(f"Required column '{drug_col}' not found")
        if ic50_col not in data.columns:
            errors.append(f"Required column '{ic50_col}' not found")
        
        if errors:
            return False, errors, warnings
        
        # Validate drug names
        drug_values = data[drug_col]
        unique_drugs = drug_values.unique()
        
        # Check for invalid drugs
        valid_drugs = config.CHEMOTHERAPY_DRUGS + config.IMMUNOTHERAPY_DRUGS + config.TARGETED_DRUGS
        invalid_drugs = [d for d in unique_drugs if d not in valid_drugs]
        
        if invalid_drugs:
            warnings.append(f"Unknown drugs found: {invalid_drugs}")
        
        # Validate IC50 values
        ic50_values = data[ic50_col]
        ic50_rule = self.validation_rules["drug_response"]["ic50"]
        
        if not self._check_type(ic50_values, ic50_rule["type"]):
            errors.append(f"Column '{ic50_col}' contains invalid data types")
        
        invalid_ic50 = ic50_values[(ic50_values < ic50_rule["min"]) | (ic50_values > ic50_rule["max"])]
        if len(invalid_ic50) > 0:
            errors.append(f"Column '{ic50_col}' contains {len(invalid_ic50)} invalid values outside range [{ic50_rule['min']}, {ic50_rule['max']}]")
        
        # Check for missing values
        missing_drug = drug_values.isna().sum()
        missing_ic50 = ic50_values.isna().sum()
        
        if missing_drug > 0:
            errors.append(f"Column '{drug_col}' has {missing_drug} missing values")
        if missing_ic50 > 0:
            errors.append(f"Column '{ic50_col}' has {missing_ic50} missing values")
        
        # Check IC50 distribution
        ic50_stats = {
            "mean": ic50_values.mean(),
            "median": ic50_values.median(),
            "std": ic50_values.std()
        }
        
        if ic50_stats["mean"] > 100:
            warnings.append(f"High mean IC50 ({ic50_stats['mean']:.2f}) may indicate data quality issues")
        
        if ic50_stats["std"] / ic50_stats["mean"] > 2:
            warnings.append(f"High IC50 variability (CV: {ic50_stats['std']/ic50_stats['mean']:.2f}) may affect model performance")
        
        is_valid = len(errors) == 0
        
        self.logger.info(f"Drug response data validation: {'PASSED' if is_valid else 'FAILED'} - Errors: {len(errors)}, Warnings: {len(warnings)}")
        
        return is_valid, errors, warnings
    
    def validate_treatment_data(
        self,
        data: pd.DataFrame,
        action_col: str = "treatment",
        reward_col: str = "outcome"
    ) -> Tuple[bool, List[str], List[str]]:
        """
        Validate treatment recommendation data
        
        Args:
            data: DataFrame with treatment data
            action_col: Column name for treatment actions
            reward_col: Column name for treatment outcomes
            
        Returns:
            Tuple of (is_valid, errors, warnings)
        """
        errors = []
        warnings = []
        
        # Check required columns
        if action_col not in data.columns:
            errors.append(f"Required column '{action_col}' not found")
        if reward_col not in data.columns:
            errors.append(f"Required column '{reward_col}' not found")
        
        if errors:
            return False, errors, warnings
        
        # Validate treatment names
        treatment_values = data[action_col]
        unique_treatments = treatment_values.unique()
        
        if len(unique_treatments) < 2:
            errors.append("Insufficient treatment diversity (need at least 2 different treatments)")
        
        # Validate reward values
        reward_values = data[reward_col]
        reward_rule = self.validation_rules["treatment"]["outcome"]
        
        if not self._check_type(reward_values, reward_rule["type"]):
            errors.append(f"Column '{reward_col}' contains invalid data types")
        
        invalid_rewards = reward_values[(reward_values < reward_rule["min"]) | (reward_values > reward_rule["max"])]
        if len(invalid_rewards) > 0:
            errors.append(f"Column '{reward_col}' contains {len(invalid_rewards)} invalid values outside range [{reward_rule['min']}, {reward_rule['max']}]")
        
        # Check for missing values
        missing_treatment = treatment_values.isna().sum()
        missing_reward = reward_values.isna().sum()
        
        if missing_treatment > 0:
            errors.append(f"Column '{action_col}' has {missing_treatment} missing values")
        if missing_reward > 0:
            errors.append(f"Column '{reward_col}' has {missing_reward} missing values")
        
        # Check reward distribution
        reward_stats = {
            "mean": reward_values.mean(),
            "success_rate": (reward_values > 0.5).mean()
        }
        
        if reward_stats["success_rate"] < 0.1:
            warnings.append(f"Very low success rate ({reward_stats['success_rate']:.2%}) may affect learning")
        elif reward_stats["success_rate"] > 0.9:
            warnings.append(f"Very high success rate ({reward_stats['success_rate']:.2%}) may indicate data issues")
        
        # Check treatment balance
        treatment_counts = treatment_values.value_counts()
        min_treatment_size = treatment_counts.min()
        max_treatment_size = treatment_counts.max()
        
        if min_treatment_size < config.MIN_COHORT_SIZE:
            warnings.append(f"Insufficient samples ({min_treatment_size}) for treatment '{treatment_counts.idxmin()}'")
        
        imbalance_ratio = max_treatment_size / min_treatment_size
        if imbalance_ratio > 10:
            warnings.append(f"High treatment imbalance (ratio: {imbalance_ratio:.1f}:1) may affect learning")
        
        is_valid = len(errors) == 0
        
        self.logger.info(f"Treatment data validation: {'PASSED' if is_valid else 'FAILED'} - Errors: {len(errors)}, Warnings: {len(warnings)}")
        
        return is_valid, errors, warnings
    
    def _check_phi_compliance(self, patient_data: Dict[str, Any]) -> List[str]:
        """Check for Protected Health Information (PHI) in patient data"""
        phi_issues = []
        
        # Convert all data to strings for pattern matching
        data_string = str(patient_data).lower()
        
        for phi_pattern in self.phi_patterns:
            matches = re.findall(phi_pattern["pattern"], data_string, re.IGNORECASE)
            if matches:
                phi_issues.append(f"Potential PHI detected: {phi_pattern['description']} - {len(matches)} occurrences")
        
        # Check for common identifiers
        if "patient_id" in patient_data or "id" in patient_data:
            phi_issues.append("Patient identifier found in data")
        
        if "name" in patient_data or "first_name" in patient_data or "last_name" in patient_data:
            phi_issues.append("Patient name found in data")
        
        if "address" in patient_data:
            phi_issues.append("Patient address found in data")
        
        if "phone" in patient_data or "telephone" in patient_data:
            phi_issues.append("Patient phone number found in data")
        
        if "email" in patient_data:
            phi_issues.append("Patient email found in data")
        
        return phi_issues
    
    def _validate_clinical_data(self, patient_data: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """Validate clinical data fields"""
        errors = []
        warnings = []
        
        clinical_rules = self.validation_rules["clinical"]
        
        for field, rule in clinical_rules.items():
            if field in patient_data:
                value = patient_data[field]
                
                # Check type
                if not self._check_single_value_type(value, rule["type"]):
                    errors.append(f"Field '{field}' has invalid type: expected {rule['type']}, got {type(value)}")
                    continue
                
                # Check range
                if "min" in rule and value < rule["min"]:
                    errors.append(f"Field '{field}' value {value} below minimum {rule['min']}")
                
                if "max" in rule and value > rule["max"]:
                    errors.append(f"Field '{field}' value {value} above maximum {rule['max']}")
                
                # Check allowed values
                if "allowed" in rule:
                    normalized_value = str(value).upper() if isinstance(value, str) else value
                    normalized_allowed = [str(v).upper() for v in rule["allowed"]]
                    
                    if normalized_value not in normalized_allowed:
                        errors.append(f"Field '{field}' value '{value}' not in allowed values: {rule['allowed']}")
        
        # Check for required clinical fields
        required_fields = ["age", "sex", "stage"]
        for field in required_fields:
            if field not in patient_data:
                warnings.append(f"Required clinical field '{field}' missing")
        
        return errors, warnings
    
    def _validate_laboratory_data(self, patient_data: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """Validate laboratory data fields"""
        errors = []
        warnings = []
        
        lab_rules = self.validation_rules["laboratory"]
        
        for field, rule in lab_rules.items():
            if field in patient_data:
                value = patient_data[field]
                
                # Check type
                if not self._check_single_value_type(value, rule["type"]):
                    errors.append(f"Laboratory field '{field}' has invalid type: expected {rule['type']}, got {type(value)}")
                    continue
                
                # Check range
                if "min" in rule and value < rule["min"]:
                    errors.append(f"Laboratory field '{field}' value {value} below minimum {rule['min']}")
                
                if "max" in rule and value > rule["max"]:
                    errors.append(f"Laboratory field '{field}' value {value} above maximum {rule['max']}")
        
        return errors, warnings
    
    def _validate_genomic_data(self, patient_data: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """Validate genomic data fields"""
        errors = []
        warnings = []
        
        genomic_rules = self.validation_rules["genomic"]
        
        for field, rule in genomic_rules.items():
            if field in patient_data:
                value = patient_data[field]
                
                # Check type
                if not isinstance(value, rule["type"]):
                    errors.append(f"Genomic field '{field}' has invalid type: expected {rule['type']}, got {type(value)}")
                    continue
                
                # Check allowed genes/pathways
                if "allowed_genes" in rule:
                    invalid_genes = [g for g in value.keys() if g not in rule["allowed_genes"]]
                    if invalid_genes:
                        warnings.append(f"Genomic field '{field}' contains unknown genes: {invalid_genes[:5]}...")
                
                if "allowed_pathways" in rule:
                    invalid_pathways = [p for p in value.keys() if p not in rule["allowed_pathways"]]
                    if invalid_pathways:
                        warnings.append(f"Genomic field '{field}' contains unknown pathways: {invalid_pathways[:5]}...")
        
        # Check for genomic data completeness
        if "mutations" not in patient_data and "cnv" not in patient_data:
            warnings.append("No genomic data available - model performance may be limited")
        
        return errors, warnings
    
    def _check_data_completeness(self, patient_data: Dict[str, Any]) -> List[str]:
        """Check for data completeness issues"""
        warnings = []
        
        total_fields = len(patient_data)
        missing_fields = sum(1 for v in patient_data.values() if v is None or v == "")
        
        if missing_fields > 0:
            missing_ratio = missing_fields / total_fields
            warnings.append(f"Data completeness issue: {missing_fields}/{total_fields} fields missing ({missing_ratio:.1%})")
            
            if missing_ratio > config.MISSING_DATA_THRESHOLD:
                warnings.append("High missing data ratio may affect prediction reliability")
        
        return warnings
    
    def _check_type(self, values: pd.Series, expected_type: Union[type, tuple]) -> bool:
        """Check if pandas Series matches expected type"""
        if isinstance(expected_type, tuple):
            return any(isinstance(values.dtype, t) or issubclass(values.dtype.type, t) for t in expected_type)
        else:
            return isinstance(values.dtype, expected_type) or issubclass(values.dtype.type, expected_type)
    
    def _check_single_value_type(self, value: Any, expected_type: Union[type, tuple]) -> bool:
        """Check if single value matches expected type"""
        if isinstance(expected_type, tuple):
            return isinstance(value, expected_type)
        else:
            return isinstance(value, expected_type)
    
    def generate_data_quality_report(
        self,
        data: pd.DataFrame,
        data_type: str = "clinical"
    ) -> Dict[str, Any]:
        """
        Generate comprehensive data quality report
        
        Args:
            data: DataFrame to analyze
            data_type: Type of data ("clinical", "genomic", "survival", etc.)
            
        Returns:
            Data quality report dictionary
        """
        report = {
            "data_type": data_type,
            "shape": data.shape,
            "columns": list(data.columns),
            "missing_values": data.isnull().sum().to_dict(),
            "data_types": data.dtypes.to_dict(),
            "memory_usage": data.memory_usage(deep=True).sum(),
            "duplicate_rows": data.duplicated().sum(),
            "validation_timestamp": datetime.now().isoformat()
        }
        
        # Add data type specific metrics
        if data_type == "clinical":
            report.update(self._clinical_quality_metrics(data))
        elif data_type == "genomic":
            report.update(self._genomic_quality_metrics(data))
        elif data_type == "survival":
            report.update(self._survival_quality_metrics(data))
        
        return report
    
    def _clinical_quality_metrics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Generate clinical data quality metrics"""
        metrics = {}
        
        # Age distribution
        if "age" in data.columns:
            metrics["age_stats"] = {
                "mean": data["age"].mean(),
                "std": data["age"].std(),
                "min": data["age"].min(),
                "max": data["age"].max(),
                "outliers": ((data["age"] < 18) | (data["age"] > 100)).sum()
            }
        
        # Sex distribution
        if "sex" in data.columns:
            metrics["sex_distribution"] = data["sex"].value_counts().to_dict()
        
        # Stage distribution
        if "stage" in data.columns:
            metrics["stage_distribution"] = data["stage"].value_counts().to_dict()
        
        return metrics
    
    def _genomic_quality_metrics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Generate genomic data quality metrics"""
        metrics = {}
        
        # Mutation frequency
        mutation_cols = [col for col in data.columns if "mutation_" in col]
        if mutation_cols:
            mutation_rates = (data[mutation_cols] > 0).mean()
            metrics["mutation_rates"] = mutation_rates.to_dict()
            metrics["most_common_mutations"] = mutation_rates.nlargest(10).to_dict()
        
        # CNV distribution
        cnv_cols = [col for col in data.columns if "cnv_" in col]
        if cnv_cols:
            metrics["cnv_stats"] = {
                "amplifications": (data[cnv_cols] > 1).sum().sum(),
                "deletions": (data[cnv_cols] < -1).sum().sum(),
                "neutral": ((data[cnv_cols] >= -1) & (data[cnv_cols] <= 1)).sum().sum()
            }
        
        return metrics
    
    def _survival_quality_metrics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Generate survival data quality metrics"""
        metrics = {}
        
        if "time" in data.columns:
            metrics["time_stats"] = {
                "median": data["time"].median(),
                "mean": data["time"].mean(),
                "max_followup": data["time"].max(),
                "censoring_rate": (data["event"] == 0).mean() if "event" in data.columns else None
            }
        
        if "event" in data.columns:
            metrics["event_distribution"] = data["event"].value_counts().to_dict()
        
        return metrics
    
    def anonymize_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Anonymize patient data by removing or hashing identifiers
        
        Args:
            data: Patient data dictionary
            
        Returns:
            Anonymized data dictionary
        """
        anonymized = data.copy()
        
        # Remove obvious identifiers
        identifiers_to_remove = ["name", "first_name", "last_name", "address", "phone", "email", "patient_id", "mrn"]
        for identifier in identifiers_to_remove:
            if identifier in anonymized:
                del anonymized[identifier]
        
        # Hash any remaining potential identifiers
        for key, value in anonymized.items():
            if isinstance(value, str) and len(value) > 20:  # Likely an identifier
                anonymized[key] = hashlib.sha256(value.encode()).hexdigest()[:16]
        
        return anonymized
