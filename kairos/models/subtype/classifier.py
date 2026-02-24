"""
Cancer Subtype Detection Classifier

Multimodal neural network for cancer subtype classification using
mutations, copy number variation, RNA pathway scores, and clinical data.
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


class MultimodalSubtypeNetwork(nn.Module):
    """Multimodal neural network for cancer subtype classification"""
    
    def __init__(
        self,
        mutation_dim: int = 30,
        cnv_dim: int = 20,
        pathway_dim: int = 50,
        clinical_dim: int = 15,  # Changed from 10 to 15 to match web interface
        hidden_dims: List[int] = [128, 64, 32],
        num_classes: int = 8,
        dropout_rate: float = 0.3
    ):
        super(MultimodalSubtypeNetwork, self).__init__()
        
        self.mutation_dim = mutation_dim
        self.cnv_dim = cnv_dim
        self.pathway_dim = pathway_dim
        self.clinical_dim = clinical_dim
        self.num_classes = num_classes
        
        # Modality-specific encoders
        self.mutation_encoder = nn.Sequential(
            nn.Linear(mutation_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.cnv_encoder = nn.Sequential(
            nn.Linear(cnv_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.pathway_encoder = nn.Sequential(
            nn.Linear(pathway_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, 64),  # Changed from 10 to 64 to handle 15 features
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Fusion layer
        fusion_input_dim = 32 + 16 + 32 + 64  # Sum of encoder outputs (mutation + cnv + pathway + clinical)
        
        # Classifier
        layers = []
        prev_dim = fusion_input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
        
        # Attention mechanism for modality weighting
        self.attention_weights = nn.Parameter(torch.ones(4) / 4)  # 4 modalities
    
    def forward(self, mutation_data, cnv_data, pathway_data, clinical_data):
        """Forward pass with multimodal inputs"""
        
        # Encode each modality
        mutation_features = self.mutation_encoder(mutation_data)
        cnv_features = self.cnv_encoder(cnv_data)
        pathway_features = self.pathway_encoder(pathway_data)
        clinical_features = self.clinical_encoder(clinical_data)
        
        # Apply attention weights
        attention = torch.softmax(self.attention_weights, dim=0)
        
        mutation_weighted = mutation_features * attention[0]
        cnv_weighted = cnv_features * attention[1]
        pathway_weighted = pathway_features * attention[2]
        clinical_weighted = clinical_features * attention[3]
        
        # Concatenate weighted features
        fused_features = torch.cat([
            mutation_weighted,
            cnv_weighted,
            pathway_weighted,
            clinical_weighted
        ], dim=1)
        
        # Classify
        logits = self.classifier(fused_features)
        probabilities = torch.softmax(logits, dim=1)
        
        return logits, probabilities, attention


class CancerSubtypeClassifier:
    """
    Cancer Subtype Detection and Early Detection Classifier
    
    Uses multimodal data to classify tumor types with explainable predictions.
    Supports 8 major cancer subtypes: BRCA, LUAD, COAD, PRAD, SKCM, GBM, OV, KIRC
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
        learning_rate: float = 0.001,
        batch_size: int = 256,
        epochs: int = 100
    ):
        self.logger = logging.getLogger(__name__)
        self.device = torch.device(device)
        self.model_path = model_path
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        
        # Cancer subtypes
        self.cancer_subtypes = config.CANCER_SUBTYPES
        self.num_classes = len(self.cancer_subtypes)
        
        # Initialize model
        self.model = MultimodalSubtypeNetwork(
            num_classes=self.num_classes
        ).to(self.device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
        # Training history
        self.training_history = {
            "train_loss": [],
            "val_loss": [],
            "accuracy": []
        }
        
        # Model performance metrics
        self.accuracy = 0.0
        self.is_trained = False
        
        # Load pretrained model if available
        if model_path and Path(model_path).exists():
            self.load_model()
    
    def prepare_modality_data(self, patient_data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare multimodal data for model input
        
        Args:
            patient_data: Dictionary containing patient data
            
        Returns:
            Tuple of (mutation_data, cnv_data, pathway_data, clinical_data)
        """
        # Mutation data
        mutations = patient_data.get("mutations", {})
        mutation_features = []
        for gene in config.DRIVER_GENES[:30]:  # Limit to first 30 genes
            mutation_features.append(1.0 if mutations.get(gene) == "mutated" else 0.0)
        
        # Pad or truncate
        while len(mutation_features) < 30:
            mutation_features.append(0.0)
        mutation_data = np.array(mutation_features[:30], dtype=np.float32)
        
        # CNV data
        cnv = patient_data.get("cnv", {})
        cnv_features = []
        for gene in config.DRIVER_GENES[:20]:  # Limit to first 20 genes
            cnv_features.append(float(cnv.get(gene, 0)) / 10.0)  # Normalize CNV
        
        # Pad or truncate
        while len(cnv_features) < 20:
            cnv_features.append(0.0)
        cnv_data = np.array(cnv_features[:20], dtype=np.float32)
        
        # Pathway data
        pathway_scores = patient_data.get("pathway_scores", {})
        pathway_features = []
        for pathway in config.HALLMARK_PATHWAYS[:50]:  # Use all 50 pathways
            pathway_features.append(float(pathway_scores.get(pathway, 0.0)))
        
        pathway_data = np.array(pathway_features[:50], dtype=np.float32)
        
        # Clinical data
        clinical_features = [
            patient_data.get("age", 65) / 100.0,  # Normalize age
            1.0 if patient_data.get("sex", "male") == "male" else 0.0,
            self._encode_stage(patient_data.get("stage", "I")),
            patient_data.get("ecog_score", 0) / 4.0,  # Normalize ECOG
            patient_data.get("tumor_size", 5.0) / 20.0,  # Normalize tumor size
            patient_data.get("lymph_nodes", 0) / 10.0,  # Normalize lymph nodes
            patient_data.get("metastatic_sites", 0) / 5.0,  # Normalize metastatic sites
            len(patient_data.get("prior_therapy", [])) / 10.0,  # Normalize prior therapies
            patient_data.get("family_history", 0),  # Family history binary
            patient_data.get("smoking_status", 0)  # Smoking status (0=never, 1=former, 2=current)
        ]
        
        clinical_data = np.array(clinical_features[:10], dtype=np.float32)
        
        return mutation_data, cnv_data, pathway_data, clinical_data
    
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
        target_col: str = "subtype"
    ) -> Dict[str, List[float]]:
        """
        Train the cancer subtype classifier
        
        Args:
            train_data: Training dataset with multimodal features
            val_data: Validation dataset (optional)
            target_col: Column name for cancer subtype labels
            
        Returns:
            Training history
        """
        self.logger.info("Starting cancer subtype classifier training")
        
        # Prepare training data
        X_train, y_train = self._prepare_training_data(train_data, target_col)
        
        # Convert to tensors
        mutation_train = torch.tensor(X_train[0], device=self.device)
        cnv_train = torch.tensor(X_train[1], device=self.device)
        pathway_train = torch.tensor(X_train[2], device=self.device)
        clinical_train = torch.tensor(X_train[3], device=self.device)
        y_train_tensor = torch.tensor(y_train, dtype=torch.long, device=self.device)
        
        # Training loop
        self.model.train()
        
        for epoch in range(self.epochs):
            total_loss = 0.0
            num_batches = 0
            
            # Mini-batch training
            for i in range(0, len(y_train_tensor), self.batch_size):
                batch_end = min(i + self.batch_size, len(y_train_tensor))
                
                batch_mutation = mutation_train[i:batch_end]
                batch_cnv = cnv_train[i:batch_end]
                batch_pathway = pathway_train[i:batch_end]
                batch_clinical = clinical_train[i:batch_end]
                batch_y = y_train_tensor[i:batch_end]
                
                # Forward pass
                logits, probabilities, attention = self.model(
                    batch_mutation, batch_cnv, batch_pathway, batch_clinical
                )
                
                # Calculate loss
                loss = self.criterion(logits, batch_y)
                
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
                val_metrics = self.validate(val_data, target_col)
                self.training_history["val_loss"].append(val_metrics["val_loss"])
                self.training_history["accuracy"].append(val_metrics["accuracy"])
                
                self.logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}, "
                               f"Val Loss = {val_metrics['val_loss']:.4f}, "
                               f"Accuracy = {val_metrics['accuracy']:.4f}")
            elif epoch % 10 == 0:
                self.logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}")
        
        # Final evaluation
        if val_data is not None:
            final_metrics = self.validate(val_data, target_col)
            self.accuracy = final_metrics["accuracy"]
        
        self.is_trained = True
        self.logger.info("Cancer subtype classifier training completed")
        
        return self.training_history
    
    def _prepare_training_data(self, data: pd.DataFrame, target_col: str) -> Tuple[Tuple[np.ndarray, ...], np.ndarray]:
        """Prepare training data from DataFrame"""
        # This is a simplified version - in practice, you'd extract modalities from DataFrame columns
        mutation_data = []
        cnv_data = []
        pathway_data = []
        clinical_data = []
        labels = []
        
        for _, row in data.iterrows():
            # Convert row to dictionary format
            patient_dict = row.to_dict()
            
            # Prepare modalities
            mutation, cnv, pathway, clinical = self.prepare_modality_data(patient_dict)
            
            mutation_data.append(mutation)
            cnv_data.append(cnv)
            pathway_data.append(pathway)
            clinical_data.append(clinical)
            
            # Convert label to index
            subtype = row[target_col]
            label_idx = self.cancer_subtypes.index(subtype) if subtype in self.cancer_subtypes else 0
            labels.append(label_idx)
        
        return (
            np.array(mutation_data),
            np.array(cnv_data),
            np.array(pathway_data),
            np.array(clinical_data)
        ), np.array(labels)
    
    def validate(
        self,
        val_data: pd.DataFrame,
        target_col: str = "subtype"
    ) -> Dict[str, float]:
        """
        Validate the model on validation data
        
        Args:
            val_data: Validation dataset
            target_col: Column name for cancer subtype labels
            
        Returns:
            Validation metrics
        """
        X_val, y_val = self._prepare_training_data(val_data, target_col)
        
        # Convert to tensors
        mutation_val = torch.tensor(X_val[0], device=self.device)
        cnv_val = torch.tensor(X_val[1], device=self.device)
        pathway_val = torch.tensor(X_val[2], device=self.device)
        clinical_val = torch.tensor(X_val[3], device=self.device)
        y_val_tensor = torch.tensor(y_val, dtype=torch.long, device=self.device)
        
        # Evaluate
        self.model.eval()
        with torch.no_grad():
            logits, probabilities, attention = self.model(
                mutation_val, cnv_val, pathway_val, clinical_val
            )
            
            # Calculate loss
            val_loss = self.criterion(logits, y_val_tensor).item()
            
            # Calculate accuracy
            predictions = torch.argmax(probabilities, dim=1)
            accuracy = (predictions == y_val_tensor).float().mean().item()
        
        return {
            "val_loss": val_loss,
            "accuracy": accuracy
        }
    
    def predict(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make cancer subtype prediction for a single patient
        
        Args:
            patient_data: Dictionary containing patient features
            
        Returns:
            Prediction dictionary with probabilities and confidence
        """
        if not self.is_trained:
            self.logger.warning("Model not trained, using random initialization")
        
        # Prepare modalities
        mutation_data, cnv_data, pathway_data, clinical_data = self.prepare_modality_data(patient_data)
        
        # Convert to tensors
        mutation_tensor = torch.tensor(mutation_data.reshape(1, -1), device=self.device)
        cnv_tensor = torch.tensor(cnv_data.reshape(1, -1), device=self.device)
        pathway_tensor = torch.tensor(pathway_data.reshape(1, -1), device=self.device)
        clinical_tensor = torch.tensor(clinical_data.reshape(1, -1), device=self.device)
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            logits, probabilities, attention = self.model(
                mutation_tensor, cnv_tensor, pathway_tensor, clinical_tensor
            )
        
        # Convert to numpy and create probability dictionary
        probs_np = probabilities.cpu().numpy().flatten()
        probability_distribution = {
            subtype: float(prob) for subtype, prob in zip(self.cancer_subtypes, probs_np)
        }
        
        # Calculate confidence
        max_prob = np.max(probs_np)
        entropy = -np.sum(probs_np * np.log(probs_np + 1e-10))
        max_entropy = np.log(len(self.cancer_subtypes))
        confidence = max_prob * (1 - entropy / max_entropy)
        
        return {
            "probabilities": probability_distribution,
            "confidence": float(confidence),
            "attention_weights": attention.cpu().numpy().tolist(),
            "entropy": float(entropy)
        }
    
    def get_feature_importance(
        self,
        patient_data: Dict[str, Any],
        method: str = "gradient"
    ) -> Dict[str, float]:
        """
        Calculate feature importance for a specific prediction
        
        Args:
            patient_data: Patient data dictionary
            method: Method for calculating importance ("gradient" or "integrated_gradients")
            
        Returns:
            Dictionary of feature names to importance scores
        """
        # Prepare modalities
        mutation_data, cnv_data, pathway_data, clinical_data = self.prepare_modality_data(patient_data)
        
        # Convert to tensors with gradients
        mutation_tensor = torch.tensor(mutation_data.reshape(1, -1), device=self.device, requires_grad=True)
        cnv_tensor = torch.tensor(cnv_data.reshape(1, -1), device=self.device, requires_grad=True)
        pathway_tensor = torch.tensor(pathway_data.reshape(1, -1), device=self.device, requires_grad=True)
        clinical_tensor = torch.tensor(clinical_data.reshape(1, -1), device=self.device, requires_grad=True)
        
        if method == "gradient":
            # Gradient-based importance
            logits, probabilities, attention = self.model(
                mutation_tensor, cnv_tensor, pathway_tensor, clinical_tensor
            )
            
            # Get predicted class
            predicted_class = torch.argmax(probabilities, dim=1)
            target_score = probabilities[0, predicted_class]
            
            # Backward pass
            self.model.zero_grad()
            target_score.backward()
            
            # Collect gradients
            importance_dict = {}
            
            # Mutation importance
            mutation_grads = mutation_tensor.grad.abs().cpu().numpy().flatten()
            for i, gene in enumerate(config.DRIVER_GENES[:30]):
                if i < len(mutation_grads):
                    importance_dict[f"mutation_{gene}"] = float(mutation_grads[i])
            
            # CNV importance
            cnv_grads = cnv_tensor.grad.abs().cpu().numpy().flatten()
            for i, gene in enumerate(config.DRIVER_GENES[:20]):
                if i < len(cnv_grads):
                    importance_dict[f"cnv_{gene}"] = float(cnv_grads[i])
            
            # Pathway importance
            pathway_grads = pathway_tensor.grad.abs().cpu().numpy().flatten()
            for i, pathway in enumerate(config.HALLMARK_PATHWAYS[:50]):
                if i < len(pathway_grads):
                    importance_dict[f"pathway_{pathway}"] = float(pathway_grads[i])
            
            # Clinical importance
            clinical_grads = clinical_tensor.grad.abs().cpu().numpy().flatten()
            clinical_features = ["age", "sex_male", "stage", "ecog_score", "tumor_size", 
                              "lymph_nodes", "metastatic_sites", "prior_therapies", 
                              "family_history", "smoking_status"]
            for i, feature in enumerate(clinical_features[:10]):
                if i < len(clinical_grads):
                    importance_dict[f"clinical_{feature}"] = float(clinical_grads[i])
            
            return importance_dict
        
        elif method == "integrated_gradients":
            # Integrated gradients (simplified version)
            # This would require more sophisticated implementation in practice
            return self._calculate_integrated_gradients(
                mutation_data, cnv_data, pathway_data, clinical_data
            )
        
        else:
            raise ValueError(f"Unknown importance method: {method}")
    
    def _calculate_integrated_gradients(
        self,
        mutation_data: np.ndarray,
        cnv_data: np.ndarray,
        pathway_data: np.ndarray,
        clinical_data: np.ndarray,
        num_steps: int = 50
    ) -> Dict[str, float]:
        """Calculate integrated gradients (simplified implementation)"""
        # Baseline (zeros)
        mutation_baseline = np.zeros_like(mutation_data)
        cnv_baseline = np.zeros_like(cnv_data)
        pathway_baseline = np.zeros_like(pathway_data)
        clinical_baseline = np.zeros_like(clinical_data)
        
        # Calculate gradients at interpolated points
        total_importance = {}
        
        for step in range(1, num_steps + 1):
            alpha = step / num_steps
            
            # Interpolate
            interp_mutation = mutation_baseline + alpha * (mutation_data - mutation_baseline)
            interp_cnv = cnv_baseline + alpha * (cnv_data - cnv_baseline)
            interp_pathway = pathway_baseline + alpha * (pathway_data - pathway_baseline)
            interp_clinical = clinical_baseline + alpha * (clinical_data - clinical_baseline)
            
            # Convert to tensors
            mutation_tensor = torch.tensor(interp_mutation.reshape(1, -1), device=self.device, requires_grad=True)
            cnv_tensor = torch.tensor(interp_cnv.reshape(1, -1), device=self.device, requires_grad=True)
            pathway_tensor = torch.tensor(interp_pathway.reshape(1, -1), device=self.device, requires_grad=True)
            clinical_tensor = torch.tensor(interp_clinical.reshape(1, -1), device=self.device, requires_grad=True)
            
            # Forward pass
            logits, probabilities, attention = self.model(
                mutation_tensor, cnv_tensor, pathway_tensor, clinical_tensor
            )
            
            # Get predicted class
            predicted_class = torch.argmax(probabilities, dim=1)
            target_score = probabilities[0, predicted_class]
            
            # Backward pass
            self.model.zero_grad()
            target_score.backward()
            
            # Accumulate gradients
            if step == 1:
                # Initialize importance dictionary
                feature_names = self._get_all_feature_names()
                total_importance = {name: 0.0 for name in feature_names}
            
            # Add gradients to total
            mutation_grads = mutation_tensor.grad.cpu().numpy().flatten()
            cnv_grads = cnv_tensor.grad.cpu().numpy().flatten()
            pathway_grads = pathway_tensor.grad.cpu().numpy().flatten()
            clinical_grads = clinical_tensor.grad.cpu().numpy().flatten()
            
            # Update importance (simplified - would need proper feature mapping)
            all_grads = np.concatenate([mutation_grads, cnv_grads, pathway_grads, clinical_grads])
            for i, (name, grad) in enumerate(zip(total_importance.keys(), all_grads)):
                if i < len(all_grads):
                    total_importance[name] += abs(grad)
        
        # Average and multiply by input difference
        feature_names = self._get_all_feature_names()
        all_inputs = np.concatenate([mutation_data, cnv_data, pathway_data, clinical_data])
        all_baselines = np.concatenate([mutation_baseline, cnv_baseline, pathway_baseline, clinical_baseline])
        
        final_importance = {}
        for i, name in enumerate(feature_names):
            if i < len(all_inputs):
                avg_grad = total_importance[name] / num_steps
                input_diff = all_inputs[i] - all_baselines[i]
                final_importance[name] = float(avg_grad * input_diff)
        
        return final_importance
    
    def _get_all_feature_names(self) -> List[str]:
        """Get all feature names for importance calculation"""
        feature_names = []
        
        # Mutation features
        for gene in config.DRIVER_GENES[:30]:
            feature_names.append(f"mutation_{gene}")
        
        # CNV features
        for gene in config.DRIVER_GENES[:20]:
            feature_names.append(f"cnv_{gene}")
        
        # Pathway features
        for pathway in config.HALLMARK_PATHWAYS[:50]:
            feature_names.append(f"pathway_{pathway}")
        
        # Clinical features
        clinical_features = ["age", "sex_male", "stage", "ecog_score", "tumor_size", 
                           "lymph_nodes", "metastatic_sites", "prior_therapies", 
                           "family_history", "smoking_status"]
        feature_names.extend(clinical_features[:10])
        
        return feature_names
    
    def save_model(self, path: str):
        """Save the trained model"""
        model_state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "cancer_subtypes": self.cancer_subtypes,
            "accuracy": self.accuracy,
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
        self.cancer_subtypes = model_state["cancer_subtypes"]
        self.accuracy = model_state["accuracy"]
        self.training_history = model_state["training_history"]
        self.is_trained = model_state["is_trained"]
        
        self.logger.info(f"Model loaded from {self.model_path}")
