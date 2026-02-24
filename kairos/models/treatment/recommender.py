"""
Treatment Recommendation System

Conservative Q-Learning agent for treatment protocol recommendation
based on historical treatment-outcome pairs and patient characteristics.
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


class TreatmentEncoder(nn.Module):
    """Encoder for patient characteristics and treatment history"""
    
    def __init__(
        self,
        clinical_dim: int = 15,
        genomic_dim: int = 100,
        hidden_dims: List[int] = [128, 64, 32],
        dropout_rate: float = 0.3
    ):
        super(TreatmentEncoder, self).__init__()
        
        # Clinical encoder
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Genomic encoder
        self.genomic_encoder = nn.Sequential(
            nn.Linear(genomic_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Fusion layer
        fusion_dim = 32 + 64  # Sum of encoder outputs
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[1], hidden_dims[2]) if len(hidden_dims) > 2 else nn.Linear(hidden_dims[1], 32)
        )
    
    def forward(self, clinical_data, genomic_data):
        clinical_features = self.clinical_encoder(clinical_data)
        genomic_features = self.genomic_encoder(genomic_data)
        
        # Concatenate and fuse
        fused = torch.cat([clinical_features, genomic_features], dim=1)
        return self.fusion(fused)


class QNetwork(nn.Module):
    """Q-Learning network for treatment value estimation"""
    
    def __init__(
        self,
        state_dim: int = 32,
        action_dim: int = 50,  # Number of treatment options
        hidden_dims: List[int] = [64, 32],
        dropout_rate: float = 0.3
    ):
        super(QNetwork, self).__init__()
        
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer (Q-values for each treatment)
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.q_network = nn.Sequential(*layers)
    
    def forward(self, state):
        return self.q_network(state)


class ConservativeQLearningAgent(nn.Module):
    """Conservative Q-Learning agent for safe treatment recommendation"""
    
    def __init__(
        self,
        clinical_dim: int = 15,
        genomic_dim: int = 100,
        action_dim: int = 50,
        hidden_dims: List[int] = [64, 32],
        dropout_rate: float = 0.3,
        alpha: float = 5.0  # Conservative Q-Learning parameter
    ):
        super(ConservativeQLearningAgent, self).__init__()
        
        self.alpha = alpha
        self.action_dim = action_dim
        
        # State encoder
        self.state_encoder = TreatmentEncoder(
            clinical_dim, genomic_dim, hidden_dims, dropout_rate
        )
        
        # Q-networks (double Q-learning)
        self.q_network1 = QNetwork(hidden_dims[-1], action_dim, hidden_dims, dropout_rate)
        self.q_network2 = QNetwork(hidden_dims[-1], action_dim, hidden_dims, dropout_rate)
        
        # Target networks
        self.target_q_network1 = QNetwork(hidden_dims[-1], action_dim, hidden_dims, dropout_rate)
        self.target_q_network2 = QNetwork(hidden_dims[-1], action_dim, hidden_dims, dropout_rate)
        
        # Initialize target networks
        self._update_target_networks()
    
    def _update_target_networks(self, tau: float = 1.0):
        """Update target networks with current network parameters"""
        for target_param, param in zip(self.target_q_network1.parameters(), self.q_network1.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
        
        for target_param, param in zip(self.target_q_network2.parameters(), self.q_network2.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
    
    def forward(self, clinical_data, genomic_data):
        """Forward pass to get Q-values"""
        state = self.state_encoder(clinical_data, genomic_data)
        q_values1 = self.q_network1(state)
        q_values2 = self.q_network2(state)
        
        # Average Q-values
        return (q_values1 + q_values2) / 2
    
    def get_target_q_values(self, clinical_data, genomic_data):
        """Get target Q-values for training"""
        with torch.no_grad():
            state = self.state_encoder(clinical_data, genomic_data)
            target_q1 = self.target_q_network1(state)
            target_q2 = self.target_q_network2(state)
            return (target_q1 + target_q2) / 2


class TreatmentRecommender:
    """
    Treatment Recommendation System
    
    Uses Conservative Q-Learning to recommend treatment protocols
    based on historical treatment-outcome pairs and patient characteristics.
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
        
        # Treatment database
        self.treatment_database = self._initialize_treatment_database()
        
        # Initialize model
        self.model = ConservativeQLearningAgent(
            action_dim=len(self.treatment_database)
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
            "success_rate": []
        }
        
        # Model performance metrics
        self.success_rate = 0.0
        self.is_trained = False
        
        # Load pretrained model if available
        if model_path and Path(model_path).exists():
            self.load_model()
    
    def _initialize_treatment_database(self) -> List[Dict[str, Any]]:
        """Initialize treatment database with protocol information"""
        treatments = []
        
        # Chemotherapy protocols
        chemo_protocols = [
            {
                "name": "Carboplatin + Paclitaxel",
                "category": "chemotherapy",
                "drugs": ["Carboplatin", "Paclitaxel"],
                "indications": ["OV", "LUAD", "BRCA"],
                "line": "first",
                "description": "Standard platinum-doublet chemotherapy"
            },
            {
                "name": "FOLFOX",
                "category": "chemotherapy", 
                "drugs": ["5-Fluorouracil", "Oxaliplatin", "Leucovorin"],
                "indications": ["COAD"],
                "line": "first",
                "description": "Colorectal cancer chemotherapy regimen"
            },
            {
                "name": "AC",
                "category": "chemotherapy",
                "drugs": ["Doxorubicin", "Cyclophosphamide"],
                "indications": ["BRCA"],
                "line": "first",
                "description": "Adriamycin-Cyclophosphamide for breast cancer"
            }
        ]
        
        # Immunotherapy protocols
        immuno_protocols = [
            {
                "name": "Pembrolizumab monotherapy",
                "category": "immunotherapy",
                "drugs": ["Pembrolizumab"],
                "indications": ["LUAD", "SKCM", "GBM"],
                "line": ["first", "second"],
                "description": "PD-1 inhibitor monotherapy"
            },
            {
                "name": "Nivolumab + Ipilimumab",
                "category": "immunotherapy",
                "drugs": ["Nivolumab", "Ipilimumab"],
                "indications": ["SKCM", "GBM"],
                "line": ["first", "second"],
                "description": "Dual checkpoint inhibition"
            }
        ]
        
        # Targeted therapy protocols
        targeted_protocols = [
            {
                "name": "EGFR TKI",
                "category": "targeted",
                "drugs": ["Osimertinib"],
                "indications": ["LUAD"],
                "line": "first",
                "description": "EGFR tyrosine kinase inhibitor",
                "biomarker": "EGFR mutation"
            },
            {
                "name": "KRAS G12C inhibitor",
                "category": "targeted",
                "drugs": ["Sotorasib"],
                "indications": ["LUAD"],
                "line": ["second", "third"],
                "description": "KRAS G12C specific inhibitor",
                "biomarker": "KRAS G12C mutation"
            },
            {
                "name": "BRAF/MEK inhibition",
                "category": "targeted",
                "drugs": ["Vemurafenib", "Cobimetinib"],
                "indications": ["SKCM"],
                "line": "first",
                "description": "BRAF and MEK inhibitor combination",
                "biomarker": "BRAF V600E mutation"
            }
        ]
        
        # Combination protocols
        combo_protocols = [
            {
                "name": "Chemo + Immunotherapy",
                "category": "combination",
                "drugs": ["Carboplatin", "Pemetrexed", "Pembrolizumab"],
                "indications": ["LUAD"],
                "line": "first",
                "description": "Chemotherapy combined with PD-1 inhibition"
            }
        ]
        
        treatments.extend(chemo_protocols)
        treatments.extend(immuno_protocols)
        treatments.extend(targeted_protocols)
        treatments.extend(combo_protocols)
        
        return treatments
    
    def prepare_clinical_features(self, patient_data: Dict[str, Any]) -> np.ndarray:
        """
        Prepare clinical features for model input
        
        Args:
            patient_data: Dictionary containing patient clinical data
            
        Returns:
            Clinical feature array
        """
        clinical_features = [
            patient_data.get("age", 65) / 100.0,  # Normalize age
            1.0 if patient_data.get("sex", "male") == "male" else 0.0,
            self._encode_stage(patient_data.get("stage", "I")),
            patient_data.get("ecog_score", 0) / 4.0,  # Normalize ECOG
            patient_data.get("tumor_size", 5.0) / 20.0,  # Normalize tumor size
            patient_data.get("lymph_nodes", 0) / 10.0,  # Normalize lymph nodes
            patient_data.get("metastatic_sites", 0) / 5.0,  # Normalize metastatic sites
            len(patient_data.get("prior_therapy", [])) / 10.0,  # Normalize prior therapies
            patient_data.get("comorbidities", 0) / 5.0,  # Normalize comorbidities
            patient_data.get("performance_status", 1.0),  # KPS/ECOG equivalent
            patient_data.get("weight_loss", 0) / 20.0,  # Normalize weight loss percentage
            patient_data.get("hemoglobin", 12.0) / 20.0,  # Normalize hemoglobin
            patient_data.get("white_blood_count", 7.0) / 20.0,  # Normalize WBC
            patient_data.get("platelet_count", 250.0) / 500.0,  # Normalize platelets
            patient_data.get("creatinine", 1.0) / 3.0  # Normalize creatinine
        ]
        
        return np.array(clinical_features, dtype=np.float32)
    
    def prepare_genomic_features(self, patient_data: Dict[str, Any]) -> np.ndarray:
        """
        Prepare genomic features for model input
        
        Args:
            patient_data: Dictionary containing patient genomic data
            
        Returns:
            Genomic feature array
        """
        genomic_features = []
        
        # Mutation features
        mutations = patient_data.get("mutations", {})
        for gene in config.DRIVER_GENES[:30]:  # Limit to first 30 genes
            genomic_features.append(1.0 if mutations.get(gene) == "mutated" else 0.0)
        
        # CNV features
        cnv = patient_data.get("cnv", {})
        for gene in config.DRIVER_GENES[:20]:  # Limit to first 20 genes
            genomic_features.append(float(cnv.get(gene, 0)) / 10.0)  # Normalize CNV
        
        # Pathway features
        pathway_scores = patient_data.get("pathway_scores", {})
        for pathway in config.HALLMARK_PATHWAYS[:50]:  # Use all 50 pathways
            genomic_features.append(float(pathway_scores.get(pathway, 0.0)))
        
        # Pad or truncate to match expected dimension
        while len(genomic_features) < 100:
            genomic_features.append(0.0)
        
        return np.array(genomic_features[:100], dtype=np.float32)
    
    def _encode_stage(self, stage: str) -> float:
        """Encode cancer stage as numeric value"""
        stage_mapping = {
            "I": 0.2, "IA": 0.15, "IB": 0.25,
            "II": 0.4, "IIA": 0.35, "IIB": 0.45,
            "III": 0.6, "IIIA": 0.55, "IIIB": 0.65, "IIIC": 0.7,
            "IV": 0.8
        }
        return stage_mapping.get(stage.upper(), 0.3)
    
    def recommend_treatments(self, patient_data: Dict[str, Any]) -> List[Tuple[str, float]]:
        """
        Recommend treatments for a single patient
        
        Args:
            patient_data: Dictionary containing patient features
            
        Returns:
            List of (treatment_name, q_value) tuples
        """
        if not self.is_trained:
            self.logger.warning("Model not trained, using random initialization")
        
        # Prepare features
        clinical_features = self.prepare_clinical_features(patient_data)
        genomic_features = self.prepare_genomic_features(patient_data)
        
        # Convert to tensors
        clinical_tensor = torch.tensor(clinical_features.reshape(1, -1), device=self.device)
        genomic_tensor = torch.tensor(genomic_features.reshape(1, -1), device=self.device)
        
        # Get Q-values
        self.model.eval()
        with torch.no_grad():
            q_values = self.model(clinical_tensor, genomic_tensor)
        
        # Convert to list of (treatment, q_value) tuples
        q_values_np = q_values.cpu().numpy().flatten()
        treatment_recommendations = []
        
        for i, (treatment, q_value) in enumerate(zip(self.treatment_database, q_values_np)):
            treatment_recommendations.append((treatment["name"], float(q_value)))
        
        # Sort by Q-value (descending)
        treatment_recommendations.sort(key=lambda x: x[1], reverse=True)
        
        return treatment_recommendations
    
    def predict(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make treatment recommendation for a single patient
        
        Args:
            patient_data: Dictionary containing patient features
            
        Returns:
            Prediction dictionary with ranked treatments and Q-values
        """
        # Get treatment recommendations
        ranked_treatments = self.recommend_treatments(patient_data)
        
        # Create Q-value dictionary
        q_values = {treatment: q_value for treatment, q_value in ranked_treatments}
        
        # Calculate confidence
        confidence = self._calculate_prediction_confidence(patient_data, ranked_treatments)
        
        return {
            "ranked_treatments": ranked_treatments,
            "q_values": q_values,
            "confidence": confidence,
            "success_rate": self.success_rate
        }
    
    def _calculate_prediction_confidence(
        self,
        patient_data: Dict[str, Any],
        ranked_treatments: List[Tuple[str, float]]
    ) -> float:
        """
        Calculate prediction confidence based on model performance and data quality
        
        Args:
            patient_data: Patient data dictionary
            ranked_treatments: Ranked treatment recommendations
            
        Returns:
            Confidence score between 0 and 1
        """
        # Base confidence from model success rate
        base_confidence = min(max(self.success_rate, 0.3), 0.95)
        
        # Adjust for data quality
        missing_clinical = sum(1 for v in patient_data.values() if v is None)
        total_features = len(patient_data)
        missing_ratio = missing_clinical / total_features if total_features > 0 else 1.0
        
        missing_penalty = missing_ratio * 0.3
        
        # Adjust for Q-value distribution
        q_values = [q for _, q in ranked_treatments]
        q_std = np.std(q_values)
        
        # High standard deviation might indicate uncertainty
        uncertainty_penalty = min(q_std / 2.0, 0.2)
        
        confidence = base_confidence - missing_penalty - uncertainty_penalty
        return max(min(confidence, 1.0), 0.1)  # Clamp between 0.1 and 1.0
    
    def train(
        self,
        train_data: pd.DataFrame,
        val_data: Optional[pd.DataFrame] = None,
        state_cols: Optional[List[str]] = None,
        action_col: str = "treatment",
        reward_col: str = "outcome"
    ) -> Dict[str, List[float]]:
        """
        Train the treatment recommender using Conservative Q-Learning
        
        Args:
            train_data: Training dataset with treatment outcomes
            val_data: Validation dataset (optional)
            state_cols: List of state feature columns
            action_col: Column name for treatment actions
            reward_col: Column name for treatment outcomes/rewards
            
        Returns:
            Training history
        """
        self.logger.info("Starting treatment recommender training")
        
        # Prepare training data
        X_train, y_train = self._prepare_training_data(
            train_data, state_cols, action_col, reward_col
        )
        
        # Convert to tensors
        clinical_train = torch.tensor(X_train[0], device=self.device)
        genomic_train = torch.tensor(X_train[1], device=self.device)
        action_train = torch.tensor(X_train[2], device=self.device)
        reward_train = torch.tensor(y_train, dtype=torch.float32, device=self.device)
        
        # Training loop
        for epoch in range(self.epochs):
            total_loss = 0.0
            num_batches = 0
            
            # Mini-batch training
            for i in range(0, len(reward_train), self.batch_size):
                batch_end = min(i + self.batch_size, len(reward_train))
                
                batch_clinical = clinical_train[i:batch_end]
                batch_genomic = genomic_train[i:batch_end]
                batch_actions = action_train[i:batch_end]
                batch_rewards = reward_train[i:batch_end]
                
                # Conservative Q-Learning update
                loss = self._conservative_ql_update(
                    batch_clinical, batch_genomic, batch_actions, batch_rewards
                )
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            self.training_history["train_loss"].append(avg_loss)
            
            # Update target networks
            if epoch % 10 == 0:
                self.model._update_target_networks(tau=0.1)
            
            # Validation
            if val_data is not None and epoch % 10 == 0:
                val_metrics = self.validate(val_data, state_cols, action_col, reward_col)
                self.training_history["val_loss"].append(val_metrics["val_loss"])
                self.training_history["success_rate"].append(val_metrics["success_rate"])
                
                self.logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}, "
                               f"Val Loss = {val_metrics['val_loss']:.4f}, "
                               f"Success Rate = {val_metrics['success_rate']:.4f}")
            elif epoch % 10 == 0:
                self.logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}")
        
        # Final evaluation
        if val_data is not None:
            final_metrics = self.validate(val_data, state_cols, action_col, reward_col)
            self.success_rate = final_metrics["success_rate"]
        
        self.is_trained = True
        self.logger.info("Treatment recommender training completed")
        
        return self.training_history
    
    def _conservative_ql_update(
        self,
        clinical_data: torch.Tensor,
        genomic_data: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor
    ) -> torch.Tensor:
        """Conservative Q-Learning update step"""
        # Current Q-values
        current_q = self.model(clinical_data, genomic_data)
        
        # Get Q-values for taken actions
        action_q_values = current_q.gather(1, actions.unsqueeze(1)).squeeze()
        
        # Conservative Q-Learning loss
        # L = (Q(s,a) - r)² + α * (E[Q(s,a)] - Q(s,a))²
        
        # First term: standard Q-learning loss
        q_loss = nn.MSELoss()(action_q_values, rewards)
        
        # Second term: conservative constraint (maximize expected Q)
        expected_q = current_q.mean(dim=1)
        conservative_loss = (expected_q - action_q_values).pow(2).mean()
        
        total_loss = q_loss + self.model.alpha * conservative_loss
        
        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        return total_loss
    
    def _prepare_training_data(
        self,
        data: pd.DataFrame,
        state_cols: Optional[List[str]],
        action_col: str,
        reward_col: str
    ) -> Tuple[Tuple[np.ndarray, ...], np.ndarray]:
        """Prepare training data from DataFrame"""
        clinical_data = []
        genomic_data = []
        actions = []
        rewards = []
        
        for _, row in data.iterrows():
            # Convert row to dictionary
            patient_dict = row.to_dict()
            
            # Prepare features
            clinical_features = self.prepare_clinical_features(patient_dict)
            genomic_features = self.prepare_genomic_features(patient_dict)
            
            # Get action (treatment) and reward (outcome)
            treatment_name = row[action_col]
            outcome = row[reward_col]
            
            # Convert treatment to action index
            action_idx = self._treatment_to_action_index(treatment_name)
            
            clinical_data.append(clinical_features)
            genomic_data.append(genomic_features)
            actions.append(action_idx)
            rewards.append(outcome)
        
        return (
            np.array(clinical_data),
            np.array(genomic_data),
            np.array(actions)
        ), np.array(rewards)
    
    def _treatment_to_action_index(self, treatment_name: str) -> int:
        """Convert treatment name to action index"""
        for i, treatment in enumerate(self.treatment_database):
            if treatment["name"] == treatment_name:
                return i
        
        # Default to first treatment if not found
        self.logger.warning(f"Treatment '{treatment_name}' not found in database")
        return 0
    
    def validate(
        self,
        val_data: pd.DataFrame,
        state_cols: Optional[List[str]],
        action_col: str,
        reward_col: str
    ) -> Dict[str, float]:
        """
        Validate the model on validation data
        
        Args:
            val_data: Validation dataset
            state_cols: List of state feature columns
            action_col: Column name for treatment actions
            reward_col: Column name for treatment outcomes/rewards
            
        Returns:
            Validation metrics
        """
        X_val, y_val = self._prepare_training_data(val_data, state_cols, action_col, reward_col)
        
        # Convert to tensors
        clinical_val = torch.tensor(X_val[0], device=self.device)
        genomic_val = torch.tensor(X_val[1], device=self.device)
        action_val = torch.tensor(X_val[2], device=self.device)
        reward_val = torch.tensor(y_val, dtype=torch.float32, device=self.device)
        
        # Evaluate
        self.model.eval()
        with torch.no_grad():
            q_values = self.model(clinical_val, genomic_val)
            action_q_values = q_values.gather(1, action_val.unsqueeze(1)).squeeze()
            
            # Calculate loss
            val_loss = nn.MSELoss()(action_q_values, reward_val).item()
            
            # Calculate success rate (positive outcomes)
            success_rate = (reward_val > 0.5).float().mean().item()
        
        return {
            "val_loss": val_loss,
            "success_rate": success_rate
        }
    
    def get_feature_importance(
        self,
        patient_data: Dict[str, Any],
        method: str = "gradient"
    ) -> Dict[str, float]:
        """
        Calculate feature importance for treatment recommendations
        
        Args:
            patient_data: Patient data dictionary
            method: Method for calculating importance ("gradient")
            
        Returns:
            Dictionary of feature names to importance scores
        """
        # Prepare features
        clinical_features = self.prepare_clinical_features(patient_data)
        genomic_features = self.prepare_genomic_features(patient_data)
        
        # Convert to tensors with gradients
        clinical_tensor = torch.tensor(clinical_features.reshape(1, -1), device=self.device, requires_grad=True)
        genomic_tensor = torch.tensor(genomic_features.reshape(1, -1), device=self.device, requires_grad=True)
        
        if method == "gradient":
            # Gradient-based importance
            q_values = self.model(clinical_tensor, genomic_tensor)
            
            # Get top recommendation
            top_action = torch.argmax(q_values, dim=1)
            target_q = q_values[0, top_action]
            
            # Backward pass
            self.model.zero_grad()
            target_q.backward()
            
            # Collect gradients
            importance_dict = {}
            
            # Clinical feature importance
            clinical_grads = clinical_tensor.grad.abs().cpu().numpy().flatten()
            clinical_features_names = [
                "age", "sex_male", "stage", "ecog_score", "tumor_size",
                "lymph_nodes", "metastatic_sites", "prior_therapies",
                "comorbidities", "performance_status", "weight_loss",
                "hemoglobin", "white_blood_count", "platelet_count", "creatinine"
            ]
            
            for i, name in enumerate(clinical_features_names):
                if i < len(clinical_grads):
                    importance_dict[f"clinical_{name}"] = float(clinical_grads[i])
            
            # Genomic feature importance
            genomic_grads = genomic_tensor.grad.abs().cpu().numpy().flatten()
            
            # Mutation importance
            for i, gene in enumerate(config.DRIVER_GENES[:30]):
                if i < len(genomic_grads):
                    importance_dict[f"mutation_{gene}"] = float(genomic_grads[i])
            
            # CNV importance
            cnv_offset = 30
            for i, gene in enumerate(config.DRIVER_GENES[:20]):
                idx = cnv_offset + i
                if idx < len(genomic_grads):
                    importance_dict[f"cnv_{gene}"] = float(genomic_grads[idx])
            
            # Pathway importance
            pathway_offset = 30 + 20
            for i, pathway in enumerate(config.HALLMARK_PATHWAYS[:50]):
                idx = pathway_offset + i
                if idx < len(genomic_grads):
                    importance_dict[f"pathway_{pathway}"] = float(genomic_grads[idx])
            
            return importance_dict
        
        else:
            raise ValueError(f"Unknown importance method: {method}")
    
    def save_model(self, path: str):
        """Save the trained model"""
        model_state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "treatment_database": self.treatment_database,
            "success_rate": self.success_rate,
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
        self.treatment_database = model_state["treatment_database"]
        self.success_rate = model_state["success_rate"]
        self.training_history = model_state["training_history"]
        self.is_trained = model_state["is_trained"]
        
        self.logger.info(f"Model loaded from {self.model_path}")
