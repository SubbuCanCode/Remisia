"""
DeepSurv Neural Cox Proportional Hazards Model

Implementation of DeepSurv for survival analysis in cancer patients.
Based on the DeepSurv paper: https://arxiv.org/abs/1606.00931
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import logging

from ...core.config import config


class DeepSurvNetwork(nn.Module):
    """Neural network for DeepSurv model"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [128, 64, 32],
        dropout_rate: float = 0.3,
        activation: str = "relu"
    ):
        super(DeepSurvNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # Build network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            elif activation == "elu":
                layers.append(nn.ELU())
            
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer (single log-risk value)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.network(x)


class DeepSurvModel:
    """
    DeepSurv: Neural Cox Proportional Hazards Model
    
    Implements a deep learning approach to survival analysis that can
    handle complex, non-linear relationships between covariates and survival.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
        input_dim: int = 100,
        hidden_dims: List[int] = [128, 64, 32],
        learning_rate: float = 0.001,
        batch_size: int = 256,
        epochs: int = 100
    ):
        self.logger = logging.getLogger(__name__)
        self.device = torch.device(device)
        self.model_path = model_path
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        
        # Initialize model
        self.model = DeepSurvNetwork(
            input_dim=input_dim,
            hidden_dims=hidden_dims
        ).to(self.device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4
        )
        
        # Training history
        self.training_history = {
            "train_loss": [],
            "val_loss": [],
            "c_index": []
        }
        
        # Model performance metrics
        self.c_index = 0.0
        self.is_trained = False
        
        # Load pretrained model if available
        if model_path and Path(model_path).exists():
            self.load_model()
    
    def negative_log_likelihood(
        self,
        risk_scores: torch.Tensor,
        times: torch.Tensor,
        events: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate negative log partial likelihood for Cox model
        
        Args:
            risk_scores: Predicted log-risk scores (batch_size, 1)
            times: Event/censoring times (batch_size,)
            events: Event indicators (1=event, 0=censored) (batch_size,)
            
        Returns:
            Negative log partial likelihood
        """
        # Sort by time (descending for proper risk set calculation)
        sort_idx = torch.argsort(times, descending=True)
        risk_scores = risk_scores[sort_idx].squeeze()
        events = events[sort_idx]
        
        # Calculate cumulative sum of exp(risk_scores)
        exp_risk = torch.exp(risk_scores)
        cum_exp_risk = torch.cumsum(exp_risk, dim=0)
        
        # Only consider uncensored events
        uncensored_mask = events == 1
        
        if not torch.any(uncensored_mask):
            return torch.tensor(0.0, device=self.device)
        
        # Calculate log likelihood for uncensored events
        risk_uncensored = risk_scores[uncensored_mask]
        cum_exp_risk_uncensored = cum_exp_risk[uncensored_mask]
        
        log_likelihood = risk_uncensored - torch.log(cum_exp_risk_uncensored + 1e-10)
        
        # Return negative log likelihood
        return -torch.mean(log_likelihood)
    
    def calculate_c_index(
        self,
        risk_scores: np.ndarray,
        times: np.ndarray,
        events: np.ndarray
    ) -> float:
        """
        Calculate Concordance Index (C-index)
        
        Args:
            risk_scores: Predicted risk scores
            times: Event/censoring times
            events: Event indicators
            
        Returns:
            C-index value
        """
        from lifelines.utils import concordance_index
        
        # Higher risk score should correlate with earlier event (lower survival time)
        # So we use negative risk scores for concordance calculation
        return concordance_index(times, -risk_scores, events)
    
    def prepare_features(self, patient_data: Dict[str, Any]) -> np.ndarray:
        """
        Prepare patient features for model input
        
        Args:
            patient_data: Dictionary containing patient features
            
        Returns:
            Feature array ready for model input
        """
        features = []
        
        # Clinical features
        features.extend([
            patient_data.get("age", 65) / 100.0,  # Normalize age
            1.0 if patient_data.get("sex", "male") == "male" else 0.0,
            self._encode_stage(patient_data.get("stage", "I")),
            patient_data.get("ecog_score", 0) / 4.0  # Normalize ECOG
        ])
        
        # Genomic features - mutations
        mutations = patient_data.get("mutations", {})
        for gene in config.DRIVER_GENES[:30]:  # Limit to first 30 genes
            features.append(1.0 if mutations.get(gene) == "mutated" else 0.0)
        
        # Copy number variation features
        cnv = patient_data.get("cnv", {})
        for gene in config.DRIVER_GENES[:20]:  # Limit to first 20 genes
            cnv_value = cnv.get(gene, 0)
            features.append(float(cnv_value) / 10.0)  # Normalize CNV
        
        # Pathway activity scores
        pathway_scores = patient_data.get("pathway_scores", {})
        for pathway in config.HALLMARK_PATHWAYS[:40]:  # Limit to first 40 pathways
            features.append(float(pathway_scores.get(pathway, 0.0)))
        
        # Treatment history features
        prior_therapy = patient_data.get("prior_therapy", [])
        features.append(len(prior_therapy) / 10.0)  # Normalize number of prior therapies
        
        # Pad or truncate to match input_dim
        features = np.array(features, dtype=np.float32)
        
        if len(features) < self.input_dim:
            # Pad with zeros
            features = np.pad(features, (0, self.input_dim - len(features)))
        elif len(features) > self.input_dim:
            # Truncate
            features = features[:self.input_dim]
        
        return features
    
    def _encode_stage(self, stage: str) -> float:
        """Encode cancer stage as numeric value"""
        stage_mapping = {
            "I": 0.2, "IA": 0.15, "IB": 0.25,
            "II": 0.4, "IIA": 0.35, "IIB": 0.45,
            "III": 0.6, "IIIA": 0.55, "IIIB": 0.65, "IIIC": 0.7,
            "IV": 0.8
        }
        return stage_mapping.get(stage.upper(), 0.3)
    
    def train(
        self,
        train_data: pd.DataFrame,
        val_data: Optional[pd.DataFrame] = None,
        time_col: str = "time",
        event_col: str = "event",
        feature_cols: Optional[List[str]] = None
    ) -> Dict[str, List[float]]:
        """
        Train the DeepSurv model
        
        Args:
            train_data: Training dataset
            val_data: Validation dataset (optional)
            time_col: Column name for survival times
            event_col: Column name for event indicators
            feature_cols: List of feature column names
            
        Returns:
            Training history
        """
        self.logger.info("Starting DeepSurv training")
        
        # Prepare training data
        if feature_cols is None:
            feature_cols = [col for col in train_data.columns if col not in [time_col, event_col]]
        
        X_train = train_data[feature_cols].values.astype(np.float32)
        times_train = train_data[time_col].values
        events_train = train_data[event_col].values
        
        # Convert to tensors
        X_train_tensor = torch.tensor(X_train, device=self.device)
        times_train_tensor = torch.tensor(times_train, dtype=torch.float32, device=self.device)
        events_train_tensor = torch.tensor(events_train, dtype=torch.float32, device=self.device)
        
        # Training loop
        self.model.train()
        
        for epoch in range(self.epochs):
            # Mini-batch training
            total_loss = 0.0
            num_batches = 0
            
            for i in range(0, len(X_train_tensor), self.batch_size):
                batch_X = X_train_tensor[i:i+self.batch_size]
                batch_times = times_train_tensor[i:i+self.batch_size]
                batch_events = events_train_tensor[i:i+self.batch_size]
                
                # Forward pass
                risk_scores = self.model(batch_X)
                
                # Calculate loss
                loss = self.negative_log_likelihood(risk_scores, batch_times, batch_events)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            self.training_history["train_loss"].append(avg_loss)
            
            # Validation
            if val_data is not None and epoch % 10 == 0:
                val_metrics = self.validate(val_data, time_col, event_col, feature_cols)
                self.training_history["val_loss"].append(val_metrics["val_loss"])
                self.training_history["c_index"].append(val_metrics["c_index"])
                
                self.logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}, "
                               f"Val Loss = {val_metrics['val_loss']:.4f}, "
                               f"C-index = {val_metrics['c_index']:.4f}")
            elif epoch % 10 == 0:
                self.logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}")
        
        # Final evaluation
        if val_data is not None:
            final_metrics = self.validate(val_data, time_col, event_col, feature_cols)
            self.c_index = final_metrics["c_index"]
        
        self.is_trained = True
        self.logger.info("DeepSurv training completed")
        
        return self.training_history
    
    def validate(
        self,
        val_data: pd.DataFrame,
        time_col: str = "time",
        event_col: str = "event",
        feature_cols: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Validate the model on validation data
        
        Args:
            val_data: Validation dataset
            time_col: Column name for survival times
            event_col: Column name for event indicators
            feature_cols: List of feature column names
            
        Returns:
            Validation metrics
        """
        if feature_cols is None:
            feature_cols = [col for col in val_data.columns if col not in [time_col, event_col]]
        
        X_val = val_data[feature_cols].values.astype(np.float32)
        times_val = val_data[time_col].values
        events_val = val_data[event_col].values
        
        # Convert to tensors
        X_val_tensor = torch.tensor(X_val, device=self.device)
        times_val_tensor = torch.tensor(times_val, dtype=torch.float32, device=self.device)
        events_val_tensor = torch.tensor(events_val, dtype=torch.float32, device=self.device)
        
        # Evaluate
        self.model.eval()
        with torch.no_grad():
            risk_scores = self.model(X_val_tensor)
            val_loss = self.negative_log_likelihood(risk_scores, times_val_tensor, events_val_tensor)
            
            # Calculate C-index
            risk_scores_np = risk_scores.cpu().numpy().flatten()
            c_index = self.calculate_c_index(risk_scores_np, times_val, events_val)
        
        return {
            "val_loss": val_loss.item(),
            "c_index": c_index
        }
    
    def predict(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make survival prediction for a single patient
        
        Args:
            patient_data: Dictionary containing patient features
            
        Returns:
            Prediction dictionary with log-hazard ratio and confidence
        """
        if not self.is_trained:
            self.logger.warning("Model not trained, using random initialization")
        
        # Prepare features
        features = self.prepare_features(patient_data)
        features_tensor = torch.tensor(features.reshape(1, -1), device=self.device)
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            log_hazard_ratio = self.model(features_tensor).item()
        
        # Calculate confidence based on model uncertainty
        confidence = self._calculate_prediction_confidence(features, log_hazard_ratio)
        
        return {
            "log_hazard_ratio": log_hazard_ratio,
            "confidence": confidence,
            "c_index": self.c_index,
            "risk_score": np.exp(log_hazard_ratio)
        }
    
    def _calculate_prediction_confidence(
        self,
        features: np.ndarray,
        prediction: float
    ) -> float:
        """
        Calculate prediction confidence based on feature completeness and model performance
        
        Args:
            features: Patient feature array
            prediction: Log-hazard ratio prediction
            
        Returns:
            Confidence score between 0 and 1
        """
        # Base confidence from model C-index
        base_confidence = min(self.c_index, 0.95)
        
        # Adjust for missing data
        missing_ratio = np.mean(features == 0.0)  # Assuming 0 indicates missing
        missing_penalty = missing_ratio * 0.3
        
        # Adjust for extreme predictions (may indicate out-of-distribution)
        extreme_penalty = 0.0
        if abs(prediction) > 3.0:  # Very high or very low risk
            extreme_penalty = 0.2
        
        confidence = base_confidence - missing_penalty - extreme_penalty
        return max(min(confidence, 1.0), 0.1)  # Clamp between 0.1 and 1.0
    
    def save_model(self, path: str):
        """Save the trained model"""
        model_state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "c_index": self.c_index,
            "training_history": self.training_history,
            "is_trained": self.is_trained
        }
        
        torch.save(model_state, path)
        self.logger.info(f"Model saved to {path}")
    
    def load_model(self):
        """Load a trained model"""
        if not self.model_path or not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        model_state = torch.load(self.model_path, map_location=self.device)
        
        self.model.load_state_dict(model_state["model_state_dict"])
        self.optimizer.load_state_dict(model_state["optimizer_state_dict"])
        self.input_dim = model_state["input_dim"]
        self.hidden_dims = model_state["hidden_dims"]
        self.c_index = model_state["c_index"]
        self.training_history = model_state["training_history"]
        self.is_trained = model_state["is_trained"]
        
        self.logger.info(f"Model loaded from {self.model_path}")
    
    def get_feature_importance(
        self,
        patient_data: Dict[str, Any],
        method: str = "gradient"
    ) -> Dict[str, float]:
        """
        Calculate feature importance for a specific prediction
        
        Args:
            patient_data: Patient data dictionary
            method: Method for calculating importance ("gradient" or "permutation")
            
        Returns:
            Dictionary of feature names to importance scores
        """
        features = self.prepare_features(patient_data)
        features_tensor = torch.tensor(features.reshape(1, -1), device=self.device, requires_grad=True)
        
        if method == "gradient":
            # Gradient-based importance
            risk_score = self.model(features_tensor)
            risk_score.backward()
            
            gradients = features_tensor.grad.abs().cpu().numpy().flatten()
            feature_names = self._get_feature_names()
            
            importance_dict = {}
            for i, (name, grad) in enumerate(zip(feature_names, gradients)):
                if i < len(gradients):
                    importance_dict[name] = float(grad)
            
            return importance_dict
        
        elif method == "permutation":
            # Permutation importance
            baseline_prediction = self.model(features_tensor).item()
            importance_dict = {}
            feature_names = self._get_feature_names()
            
            for i, name in enumerate(feature_names):
                if i >= features.shape[0]:
                    break
                
                # Permute feature
                original_value = features[i]
                features[i] = np.random.normal(0, 1)  # Random value
                
                permuted_tensor = torch.tensor(features.reshape(1, -1), device=self.device)
                permuted_prediction = self.model(permuted_tensor).item()
                
                # Calculate importance as change in prediction
                importance = abs(baseline_prediction - permuted_prediction)
                importance_dict[name] = importance
                
                # Restore original value
                features[i] = original_value
            
            return importance_dict
        
        else:
            raise ValueError(f"Unknown importance method: {method}")
    
    def _get_feature_names(self) -> List[str]:
        """Get feature names for importance calculation"""
        feature_names = []
        
        # Clinical features
        feature_names.extend(["age", "sex_male", "stage", "ecog_score"])
        
        # Mutation features
        for gene in config.DRIVER_GENES[:30]:
            feature_names.append(f"mutation_{gene}")
        
        # CNV features
        for gene in config.DRIVER_GENES[:20]:
            feature_names.append(f"cnv_{gene}")
        
        # Pathway features
        for pathway in config.HALLMARK_PATHWAYS[:40]:
            feature_names.append(f"pathway_{pathway}")
        
        # Treatment features
        feature_names.append("prior_therapies")
        
        # Pad if necessary
        while len(feature_names) < self.input_dim:
            feature_names.append(f"feature_{len(feature_names)}")
        
        return feature_names[:self.input_dim]
