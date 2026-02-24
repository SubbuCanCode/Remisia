"""
Data processing utilities for KAIROS

Handles data preprocessing, feature engineering, and data validation
for all KAIROS models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.model_selection import train_test_split
import warnings

from ..core.config import config


class DataProcessor:
    """
    Data processing utilities for KAIROS models
    
    Handles preprocessing, feature engineering, and data preparation
    for survival analysis, subtype classification, drug response,
    and treatment recommendation models.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Initialize preprocessors
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        
        # Feature mappings
        self.feature_mappings = {}
        
    def preprocess_survival_data(
        self,
        data: pd.DataFrame,
        time_col: str = "time",
        event_col: str = "event",
        feature_cols: Optional[List[str]] = None,
        fit_transformers: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Preprocess data for survival analysis
        
        Args:
            data: Input DataFrame
            time_col: Column name for survival times
            event_col: Column name for event indicators
            feature_cols: List of feature column names
            fit_transformers: Whether to fit preprocessing transformers
            
        Returns:
            Tuple of (processed_data, preprocessing_info)
        """
        self.logger.info("Preprocessing survival analysis data")
        
        # Validate required columns
        if time_col not in data.columns:
            raise ValueError(f"Time column '{time_col}' not found in data")
        if event_col not in data.columns:
            raise ValueError(f"Event column '{event_col}' not found in data")
        
        # Make a copy to avoid modifying original data
        processed_data = data.copy()
        
        # Handle missing values in time and event columns
        processed_data = processed_data.dropna(subset=[time_col, event_col])
        
        # Ensure positive survival times
        processed_data = processed_data[processed_data[time_col] > 0]
        
        # Ensure event indicators are binary
        processed_data[event_col] = processed_data[event_col].astype(int)
        processed_data = processed_data[(processed_data[event_col] == 0) | (processed_data[event_col] == 1)]
        
        # Select feature columns
        if feature_cols is None:
            feature_cols = [col for col in processed_data.columns if col not in [time_col, event_col]]
        
        # Process features
        processed_features = self._process_features(
            processed_data[feature_cols],
            "survival",
            fit_transformers
        )
        
        # Combine with time and event columns
        final_data = pd.concat([
            processed_features,
            processed_data[[time_col, event_col]]
        ], axis=1)
        
        # Store preprocessing info
        preprocessing_info = {
            "original_shape": data.shape,
            "processed_shape": final_data.shape,
            "feature_columns": feature_cols,
            "time_column": time_col,
            "event_column": event_col,
            "missing_values_handled": data.shape[0] - final_data.shape[0]
        }
        
        self.logger.info(f"Survival data preprocessing complete: {preprocessing_info}")
        
        return final_data, preprocessing_info
    
    def preprocess_subtype_data(
        self,
        data: pd.DataFrame,
        target_col: str = "subtype",
        feature_cols: Optional[List[str]] = None,
        fit_transformers: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Preprocess data for cancer subtype classification
        
        Args:
            data: Input DataFrame
            target_col: Column name for cancer subtypes
            feature_cols: List of feature column names
            fit_transformers: Whether to fit preprocessing transformers
            
        Returns:
            Tuple of (processed_data, preprocessing_info)
        """
        self.logger.info("Preprocessing cancer subtype data")
        
        # Validate target column
        if target_col not in data.columns:
            raise ValueError(f"Target column '{target_col}' not found in data")
        
        # Make a copy
        processed_data = data.copy()
        
        # Remove rows with missing target values
        processed_data = processed_data.dropna(subset=[target_col])
        
        # Validate subtypes
        unique_subtypes = processed_data[target_col].unique()
        invalid_subtypes = [s for s in unique_subtypes if s not in config.CANCER_SUBTYPES]
        
        if invalid_subtypes:
            self.logger.warning(f"Invalid subtypes found: {invalid_subtypes}")
            processed_data = processed_data[processed_data[target_col].isin(config.CANCER_SUBTYPES)]
        
        # Select feature columns
        if feature_cols is None:
            feature_cols = [col for col in processed_data.columns if col != target_col]
        
        # Process features
        processed_features = self._process_features(
            processed_data[feature_cols],
            "subtype",
            fit_transformers
        )
        
        # Encode target labels
        if fit_transformers:
            if "subtype" not in self.encoders:
                self.encoders["subtype"] = LabelEncoder()
            
            encoded_target = self.encoders["subtype"].fit_transform(processed_data[target_col])
        else:
            if "subtype" not in self.encoders:
                raise ValueError("Target encoder not fitted. Set fit_transformers=True for first use.")
            
            encoded_target = self.encoders["subtype"].transform(processed_data[target_col])
        
        # Combine with encoded target
        final_data = pd.concat([
            processed_features,
            pd.Series(encoded_target, name=f"{target_col}_encoded")
        ], axis=1)
        
        # Store preprocessing info
        preprocessing_info = {
            "original_shape": data.shape,
            "processed_shape": final_data.shape,
            "feature_columns": feature_cols,
            "target_column": target_col,
            "unique_subtypes": unique_subtypes.tolist(),
            "class_distribution": processed_data[target_col].value_counts().to_dict(),
            "missing_values_handled": data.shape[0] - final_data.shape[0]
        }
        
        self.logger.info(f"Subtype data preprocessing complete: {preprocessing_info}")
        
        return final_data, preprocessing_info
    
    def preprocess_drug_response_data(
        self,
        data: pd.DataFrame,
        drug_col: str = "drug_name",
        ic50_col: str = "ic50",
        feature_cols: Optional[List[str]] = None,
        fit_transformers: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Preprocess data for drug response prediction
        
        Args:
            data: Input DataFrame
            drug_col: Column name for drug names
            ic50_col: Column name for IC50 values
            feature_cols: List of feature column names
            fit_transformers: Whether to fit preprocessing transformers
            
        Returns:
            Tuple of (processed_data, preprocessing_info)
        """
        self.logger.info("Preprocessing drug response data")
        
        # Validate required columns
        if drug_col not in data.columns:
            raise ValueError(f"Drug column '{drug_col}' not found in data")
        if ic50_col not in data.columns:
            raise ValueError(f"IC50 column '{ic50_col}' not found in data")
        
        # Make a copy
        processed_data = data.copy()
        
        # Remove rows with missing values
        processed_data = processed_data.dropna(subset=[drug_col, ic50_col])
        
        # Validate IC50 values (should be positive)
        processed_data = processed_data[processed_data[ic50_col] > 0]
        
        # Log-transform IC50 values for better modeling
        processed_data[f"{ic50_col}_log"] = np.log(processed_data[ic50_col])
        
        # Select feature columns
        if feature_cols is None:
            feature_cols = [col for col in processed_data.columns if col not in [drug_col, ic50_col, f"{ic50_col}_log"]]
        
        # Process features
        processed_features = self._process_features(
            processed_data[feature_cols],
            "drug_response",
            fit_transformers
        )
        
        # Encode drug names
        if fit_transformers:
            if "drug_name" not in self.encoders:
                self.encoders["drug_name"] = LabelEncoder()
            
            encoded_drugs = self.encoders["drug_name"].fit_transform(processed_data[drug_col])
        else:
            if "drug_name" not in self.encoders:
                raise ValueError("Drug encoder not fitted. Set fit_transformers=True for first use.")
            
            encoded_drugs = self.encoders["drug_name"].transform(processed_data[drug_col])
        
        # Combine processed data
        final_data = pd.concat([
            processed_features,
            pd.Series(encoded_drugs, name=f"{drug_col}_encoded"),
            processed_data[f"{ic50_col}_log"]
        ], axis=1)
        
        # Store preprocessing info
        preprocessing_info = {
            "original_shape": data.shape,
            "processed_shape": final_data.shape,
            "feature_columns": feature_cols,
            "drug_column": drug_col,
            "ic50_column": ic50_col,
            "unique_drugs": processed_data[drug_col].nunique(),
            "ic50_range": {
                "min": processed_data[ic50_col].min(),
                "max": processed_data[ic50_col].max(),
                "median": processed_data[ic50_col].median()
            },
            "missing_values_handled": data.shape[0] - final_data.shape[0]
        }
        
        self.logger.info(f"Drug response data preprocessing complete: {preprocessing_info}")
        
        return final_data, preprocessing_info
    
    def preprocess_treatment_data(
        self,
        data: pd.DataFrame,
        state_cols: Optional[List[str]] = None,
        action_col: str = "treatment",
        reward_col: str = "outcome",
        fit_transformers: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Preprocess data for treatment recommendation
        
        Args:
            data: Input DataFrame
            state_cols: List of state feature columns
            action_col: Column name for treatment actions
            reward_col: Column name for treatment outcomes
            fit_transformers: Whether to fit preprocessing transformers
            
        Returns:
            Tuple of (processed_data, preprocessing_info)
        """
        self.logger.info("Preprocessing treatment recommendation data")
        
        # Validate required columns
        if action_col not in data.columns:
            raise ValueError(f"Action column '{action_col}' not found in data")
        if reward_col not in data.columns:
            raise ValueError(f"Reward column '{reward_col}' not found in data")
        
        # Make a copy
        processed_data = data.copy()
        
        # Remove rows with missing values
        processed_data = processed_data.dropna(subset=[action_col, reward_col])
        
        # Select state columns
        if state_cols is None:
            state_cols = [col for col in processed_data.columns if col not in [action_col, reward_col]]
        
        # Process state features
        processed_states = self._process_features(
            processed_data[state_cols],
            "treatment",
            fit_transformers
        )
        
        # Encode actions (treatments)
        if fit_transformers:
            if "treatment" not in self.encoders:
                self.encoders["treatment"] = LabelEncoder()
            
            encoded_actions = self.encoders["treatment"].fit_transform(processed_data[action_col])
        else:
            if "treatment" not in self.encoders:
                raise ValueError("Treatment encoder not fitted. Set fit_transformers=True for first use.")
            
            encoded_actions = self.encoders["treatment"].transform(processed_data[action_col])
        
        # Normalize rewards to [0, 1] range
        reward_values = processed_data[reward_col]
        reward_min, reward_max = reward_values.min(), reward_values.max()
        
        if fit_transformers:
            self.feature_mappings["reward_scaling"] = {"min": reward_min, "max": reward_max}
        else:
            reward_min = self.feature_mappings["reward_scaling"]["min"]
            reward_max = self.feature_mappings["reward_scaling"]["max"]
        
        if reward_max > reward_min:
            normalized_rewards = (reward_values - reward_min) / (reward_max - reward_min)
        else:
            normalized_rewards = reward_values  # If all values are the same
        
        # Combine processed data
        final_data = pd.concat([
            processed_states,
            pd.Series(encoded_actions, name=f"{action_col}_encoded"),
            pd.Series(normalized_rewards, name=f"{reward_col}_normalized")
        ], axis=1)
        
        # Store preprocessing info
        preprocessing_info = {
            "original_shape": data.shape,
            "processed_shape": final_data.shape,
            "state_columns": state_cols,
            "action_column": action_col,
            "reward_column": reward_col,
            "unique_treatments": processed_data[action_col].nunique(),
            "reward_range": {
                "original_min": reward_min,
                "original_max": reward_max,
                "normalized_min": normalized_rewards.min(),
                "normalized_max": normalized_rewards.max()
            },
            "missing_values_handled": data.shape[0] - final_data.shape[0]
        }
        
        self.logger.info(f"Treatment data preprocessing complete: {preprocessing_info}")
        
        return final_data, preprocessing_info
    
    def _process_features(
        self,
        features: pd.DataFrame,
        model_type: str,
        fit_transformers: bool
    ) -> pd.DataFrame:
        """
        Process features for a specific model type
        
        Args:
            features: Feature DataFrame
            model_type: Type of model ("survival", "subtype", "drug_response", "treatment")
            fit_transformers: Whether to fit preprocessing transformers
            
        Returns:
            Processed feature DataFrame
        """
        processed_features = features.copy()
        
        # Handle missing values
        processed_features = self._handle_missing_values(
            processed_features, model_type, fit_transformers
        )
        
        # Encode categorical variables
        processed_features = self._encode_categorical_features(
            processed_features, model_type, fit_transformers
        )
        
        # Scale numerical features
        processed_features = self._scale_numerical_features(
            processed_features, model_type, fit_transformers
        )
        
        return processed_features
    
    def _handle_missing_values(
        self,
        features: pd.DataFrame,
        model_type: str,
        fit_transformers: bool
    ) -> pd.DataFrame:
        """Handle missing values in features"""
        processed_features = features.copy()
        
        # Separate numerical and categorical columns
        numerical_cols = processed_features.select_dtypes(include=[np.number]).columns
        categorical_cols = processed_features.select_dtypes(include=['object', 'category']).columns
        
        # Handle numerical missing values
        if len(numerical_cols) > 0:
            imputer_key = f"{model_type}_numerical"
            
            if fit_transformers:
                if imputer_key not in self.imputers:
                    self.imputers[imputer_key] = KNNImputer(n_neighbors=5)
                
                processed_features[numerical_cols] = self.imputers[imputer_key].fit_transform(
                    processed_features[numerical_cols]
                )
            else:
                if imputer_key not in self.imputers:
                    # Fallback to simple imputation
                    processed_features[numerical_cols] = processed_features[numerical_cols].fillna(
                        processed_features[numerical_cols].median()
                    )
                else:
                    processed_features[numerical_cols] = self.imputers[imputer_key].transform(
                        processed_features[numerical_cols]
                    )
        
        # Handle categorical missing values
        if len(categorical_cols) > 0:
            imputer_key = f"{model_type}_categorical"
            
            if fit_transformers:
                if imputer_key not in self.imputers:
                    self.imputers[imputer_key] = SimpleImputer(strategy='most_frequent')
                
                processed_features[categorical_cols] = self.imputers[imputer_key].fit_transform(
                    processed_features[categorical_cols]
                )
            else:
                if imputer_key not in self.imputers:
                    # Fallback to simple imputation
                    processed_features[categorical_cols] = processed_features[categorical_cols].fillna(
                        processed_features[categorical_cols].mode().iloc[0]
                    )
                else:
                    processed_features[categorical_cols] = self.imputers[imputer_key].transform(
                        processed_features[categorical_cols]
                    )
        
        return processed_features
    
    def _encode_categorical_features(
        self,
        features: pd.DataFrame,
        model_type: str,
        fit_transformers: bool
    ) -> pd.DataFrame:
        """Encode categorical features"""
        processed_features = features.copy()
        
        # Identify categorical columns
        categorical_cols = processed_features.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            encoder_key = f"{model_type}_{col}"
            
            if fit_transformers:
                if encoder_key not in self.encoders:
                    self.encoders[encoder_key] = LabelEncoder()
                
                # Handle unseen categories during transform
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        processed_features[col] = self.encoders[encoder_key].fit_transform(
                            processed_features[col]
                        )
                    except ValueError:
                        # Handle unseen categories
                        unique_values = processed_features[col].unique()
                        known_values = self.encoders[encoder_key].classes_
                        
                        # Map unseen values to -1
                        mapping = {val: idx for idx, val in enumerate(known_values)}
                        processed_features[col] = processed_features[col].map(
                            lambda x: mapping.get(x, -1)
                        )
            else:
                if encoder_key not in self.encoders:
                    # Fallback: treat categorical as numerical
                    processed_features[col] = pd.to_numeric(processed_features[col], errors='coerce')
                    processed_features[col] = processed_features[col].fillna(0)
                else:
                    # Handle unseen categories
                    known_values = self.encoders[encoder_key].classes_
                    mapping = {val: idx for idx, val in enumerate(known_values)}
                    processed_features[col] = processed_features[col].map(
                        lambda x: mapping.get(x, -1)
                    )
        
        return processed_features
    
    def _scale_numerical_features(
        self,
        features: pd.DataFrame,
        model_type: str,
        fit_transformers: bool
    ) -> pd.DataFrame:
        """Scale numerical features"""
        processed_features = features.copy()
        
        # Identify numerical columns (excluding encoded categorical)
        numerical_cols = processed_features.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) > 0:
            scaler_key = f"{model_type}_scaler"
            
            if fit_transformers:
                if scaler_key not in self.scalers:
                    self.scalers[scaler_key] = StandardScaler()
                
                processed_features[numerical_cols] = self.scalers[scaler_key].fit_transform(
                    processed_features[numerical_cols]
                )
            else:
                if scaler_key not in self.scalers:
                    # Fallback: no scaling
                    pass
                else:
                    processed_features[numerical_cols] = self.scalers[scaler_key].transform(
                        processed_features[numerical_cols]
                    )
        
        return processed_features
    
    def split_data(
        self,
        data: pd.DataFrame,
        test_size: float = 0.2,
        val_size: Optional[float] = None,
        random_state: int = 42,
        stratify_col: Optional[str] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Split data into train/validation/test sets
        
        Args:
            data: Input DataFrame
            test_size: Proportion of data for test set
            val_size: Proportion of training data for validation set
            random_state: Random seed
            stratify_col: Column to stratify by
            
        Returns:
            Dictionary with train/val/test DataFrames
        """
        split_result = {}
        
        # Determine stratification
        stratify = data[stratify_col] if stratify_col and stratify_col in data.columns else None
        
        # First split: train+val vs test
        train_val_data, test_data = train_test_split(
            data,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify
        )
        
        split_result["test"] = test_data
        
        # Second split: train vs val (if validation set requested)
        if val_size is not None:
            val_size_adjusted = val_size / (1 - test_size)
            
            stratify_train_val = train_val_data[stratify_col] if stratify_col and stratify_col in train_val_data.columns else None
            
            train_data, val_data = train_test_split(
                train_val_data,
                test_size=val_size_adjusted,
                random_state=random_state,
                stratify=stratify_train_val
            )
            
            split_result["train"] = train_data
            split_result["val"] = val_data
        else:
            split_result["train"] = train_val_data
        
        self.logger.info(f"Data split complete: { {k: v.shape for k, v in split_result.items()} }")
        
        return split_result
    
    def create_patient_profile(
        self,
        patient_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create standardized patient profile from raw data
        
        Args:
            patient_data: Raw patient data dictionary
            
        Returns:
            Standardized patient profile
        """
        profile = {}
        
        # Clinical features (15 total)
        profile["age"] = float(patient_data.get("age", 65))
        profile["sex"] = str(patient_data.get("sex", "male")).lower()
        profile["stage"] = str(patient_data.get("stage", "I")).upper()
        profile["ecog_score"] = int(patient_data.get("ecog_score", 0))
        profile["tumor_size"] = float(patient_data.get("tumor_size", 5.0))
        profile["lymph_nodes"] = int(patient_data.get("lymph_nodes", 0))
        profile["metastatic_sites"] = int(patient_data.get("metastatic_sites", 0))
        
        # Additional clinical features to reach 15 total
        profile["performance_status"] = float(patient_data.get("performance_status", 80.0))
        profile["weight_loss"] = float(patient_data.get("weight_loss", 5.0))
        profile["ldh"] = float(patient_data.get("ldh", 200.0))
        profile["alkaline_phosphatase"] = float(patient_data.get("alkaline_phosphatase", 100.0))
        profile["total_bilirubin"] = float(patient_data.get("total_bilirubin", 1.0))
        profile["albumin"] = float(patient_data.get("albumin", 4.0))
        profile["neutrophil_count"] = float(patient_data.get("neutrophil_count", 4.5))
        
        # Genomic features (35 total)
        profile["mutations"] = patient_data.get("mutations", {})
        profile["cnv"] = patient_data.get("cnv", {})
        profile["pathway_scores"] = patient_data.get("pathway_scores", {})
        
        # Treatment history
        profile["prior_therapy"] = patient_data.get("prior_therapy", [])
        profile["family_history"] = int(patient_data.get("family_history", 0))
        profile["smoking_status"] = int(patient_data.get("smoking_status", 0))
        
        # Laboratory values (4 total)
        profile["hemoglobin"] = float(patient_data.get("hemoglobin", 12.0))
        profile["white_blood_count"] = float(patient_data.get("white_blood_count", 7.0))
        profile["platelet_count"] = float(patient_data.get("platelet_count", 250.0))
        profile["creatinine"] = float(patient_data.get("creatinine", 1.0))
        
        # Comorbidities (additional features)
        profile["comorbidities"] = int(patient_data.get("comorbidities", 0))
        
        return profile
    
    def save_preprocessors(self, filepath: str):
        """Save all preprocessing transformers"""
        import pickle
        
        preprocessors = {
            "scalers": self.scalers,
            "encoders": self.encoders,
            "imputers": self.imputers,
            "feature_mappings": self.feature_mappings
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(preprocessors, f)
        
        self.logger.info(f"Preprocessors saved to {filepath}")
    
    def load_preprocessors(self, filepath: str):
        """Load all preprocessing transformers"""
        import pickle
        
        with open(filepath, 'rb') as f:
            preprocessors = pickle.load(f)
        
        self.scalers = preprocessors["scalers"]
        self.encoders = preprocessors["encoders"]
        self.imputers = preprocessors["imputers"]
        self.feature_mappings = preprocessors["feature_mappings"]
        
        self.logger.info(f"Preprocessors loaded from {filepath}")
