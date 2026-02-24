"""
Drug Response Prediction Model

Predicts drug sensitivity (IC50) based on molecular profiles using
graph neural networks and molecular fingerprints.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import logging
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from ...core.config import config


class MolecularFingerprintEncoder(nn.Module):
    """Encoder for molecular fingerprints"""
    
    def __init__(
        self,
        fingerprint_dim: int = 2048,
        hidden_dims: List[int] = [512, 256, 128],
        dropout_rate: float = 0.3
    ):
        super(MolecularFingerprintEncoder, self).__init__()
        
        layers = []
        prev_dim = fingerprint_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
    
    def forward(self, fingerprints):
        return self.encoder(fingerprints)


class GenomicEncoder(nn.Module):
    """Encoder for genomic features"""
    
    def __init__(
        self,
        mutation_dim: int = 30,
        cnv_dim: int = 20,
        pathway_dim: int = 50,
        hidden_dims: List[int] = [128, 64, 32],
        dropout_rate: float = 0.3
    ):
        super(GenomicEncoder, self).__init__()
        
        # Mutation encoder
        self.mutation_encoder = nn.Sequential(
            nn.Linear(mutation_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # CNV encoder
        self.cnv_encoder = nn.Sequential(
            nn.Linear(cnv_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Pathway encoder
        self.pathway_encoder = nn.Sequential(
            nn.Linear(pathway_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Fusion layer
        fusion_dim = 32 + 16 + 64  # Sum of encoder outputs (mutation + cnv + pathway)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[1], 64)  # Changed output to 64 to match combined_input_dim
        )
    
    def forward(self, mutation_data, cnv_data, pathway_data):
        mutation_features = self.mutation_encoder(mutation_data)
        cnv_features = self.cnv_encoder(cnv_data)
        pathway_features = self.pathway_encoder(pathway_data)
        
        # Concatenate and fuse
        fused = torch.cat([mutation_features, cnv_features, pathway_features], dim=1)
        return self.fusion(fused)


class DrugResponseNetwork(nn.Module):
    """Combined network for drug response prediction"""
    
    def __init__(
        self,
        fingerprint_dim: int = 2048,
        mutation_dim: int = 30,
        cnv_dim: int = 20,
        pathway_dim: int = 50,
        hidden_dims: List[int] = [64, 32],
        dropout_rate: float = 0.3
    ):
        super(DrugResponseNetwork, self).__init__()
        
        # Encoders
        self.molecular_encoder = MolecularFingerprintEncoder(fingerprint_dim)
        self.genomic_encoder = GenomicEncoder(mutation_dim, cnv_dim, pathway_dim)
        
        # Combined predictor
        combined_input_dim = 128 + 64  # molecular + genomic encoder outputs (updated genomic encoder output)
        
        layers = []
        prev_dim = combined_input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer (IC50 prediction)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.predictor = nn.Sequential(*layers)
        
        # Attention mechanism for drug vs genomic importance
        self.attention_weights = nn.Parameter(torch.ones(2) / 2)
    
    def forward(self, fingerprints, mutation_data, cnv_data, pathway_data):
        # Encode molecular and genomic features
        molecular_features = self.molecular_encoder(fingerprints)
        genomic_features = self.genomic_encoder(mutation_data, cnv_data, pathway_data)
        
        # Apply attention weights
        attention = torch.softmax(self.attention_weights, dim=0)
        molecular_weighted = molecular_features * attention[0]
        genomic_weighted = genomic_features * attention[1]
        
        # Combine and predict
        combined = torch.cat([molecular_weighted, genomic_weighted], dim=1)
        ic50_log = self.predictor(combined)
        
        return ic50_log, attention


class DrugResponsePredictor:
    """
    Drug Response Prediction Model
    
    Predicts IC50 values for chemotherapy, immunotherapy, and targeted agents
    based on patient molecular profiles and drug molecular fingerprints.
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
        
        # Drug database
        self.drug_database = self._initialize_drug_database()
        
        # Initialize model
        self.model = DrugResponseNetwork().to(self.device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4
        )
        
        self.criterion = nn.MSELoss()
        
        # Training history
        self.training_history = {
            "train_loss": [],
            "val_loss": [],
            "r2_score": []
        }
        
        # Model performance metrics
        self.r2_score = 0.0
        self.is_trained = False
        
        # Load pretrained model if available
        if model_path and Path(model_path).exists():
            self.load_model()
    
    def _initialize_drug_database(self) -> Dict[str, Dict[str, Any]]:
        """Initialize drug database with molecular information"""
        drug_db = {}
        
        # Chemotherapy drugs
        chemo_drugs = config.CHEMOTHERAPY_DRUGS
        for drug in chemo_drugs:
            drug_db[drug] = {
                "category": "chemotherapy",
                "smiles": self._get_drug_smiles(drug),
                "description": f"Chemotherapy agent: {drug}"
            }
        
        # Immunotherapy drugs
        immuno_drugs = config.IMMUNOTHERAPY_DRUGS
        for drug in immuno_drugs:
            drug_db[drug] = {
                "category": "immunotherapy",
                "smiles": self._get_drug_smiles(drug),
                "description": f"Immunotherapy agent: {drug}"
            }
        
        # Targeted therapy drugs
        targeted_drugs = config.TARGETED_DRUGS
        for drug in targeted_drugs:
            drug_db[drug] = {
                "category": "targeted",
                "smiles": self._get_drug_smiles(drug),
                "description": f"Targeted therapy agent: {drug}"
            }
        
        return drug_db
    
    def _get_drug_smiles(self, drug_name: str) -> str:
        """Get SMILES string for a drug (simplified - would use actual database in practice)"""
        # This is a placeholder - in practice, you'd use a real drug database
        smiles_map = {
            "Cisplatin": "Cl[Pt]Cl",
            "Carboplatin": "O=C[O-].[O-]C(=O)N[Pt]N(C(=O)[O-])C(=O)[O-]",
            "Paclitaxel": "CC1=CC=CC=C1C(=O)OC2(C(=O)O)C=CC3=CC=CC=C3C2C4CC5=CC=CC=C5C4",
            "Pembrolizumab": "",  # Large molecules - would need different representation
            "Sotorasib": "CC1=CC=C(C=C1)C2=CN=C(N2)C3=CN=CN=C3",
            "Erlotinib": "COCC1=CC=C(C=C1)C2=NC3=CC=CN=C3N2",
            # Add more as needed
        }
        return smiles_map.get(drug_name, "")
    
    def calculate_molecular_fingerprint(self, smiles: str) -> np.ndarray:
        """
        Calculate molecular fingerprint from SMILES string
        
        Args:
            smiles: SMILES string of the molecule
            
        Returns:
            Molecular fingerprint array
        """
        if not smiles:
            # Return zeros for large molecules or missing SMILES
            return np.zeros(2048, dtype=np.float32)
        
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.zeros(2048, dtype=np.float32)
            
            # Calculate Morgan fingerprint (ECFP4)
            fingerprint = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            
            # Convert to numpy array
            fp_array = np.zeros((2048,), dtype=np.float32)
            for bit in fingerprint.GetOnBits():
                fp_array[bit] = 1.0
            
            return fp_array
        
        except Exception as e:
            self.logger.warning(f"Failed to calculate fingerprint for {smiles}: {e}")
            return np.zeros(2048, dtype=np.float32)
    
    def prepare_genomic_features(self, patient_data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare genomic features for model input
        
        Args:
            patient_data: Dictionary containing patient genomic data
            
        Returns:
            Tuple of (mutation_data, cnv_data, pathway_data)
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
        
        return mutation_data, cnv_data, pathway_data
    
    def predict_drug_responses(self, patient_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Predict IC50 values for all drugs in database
        
        Args:
            patient_data: Dictionary containing patient genomic data
            
        Returns:
            Dictionary mapping drug names to predicted IC50 values
        """
        if not self.is_trained:
            self.logger.warning("Model not trained, using random initialization")
        
        # Prepare genomic features
        mutation_data, cnv_data, pathway_data = self.prepare_genomic_features(patient_data)
        
        # Convert to tensors
        mutation_tensor = torch.tensor(mutation_data, device=self.device)
        cnv_tensor = torch.tensor(cnv_data, device=self.device)
        pathway_tensor = torch.tensor(pathway_data, device=self.device)
        
        # Predict for each drug
        ic50_predictions = {}
        
        self.model.eval()
        with torch.no_grad():
            for drug_name, drug_info in self.drug_database.items():
                # Calculate molecular fingerprint
                fingerprint = self.calculate_molecular_fingerprint(drug_info["smiles"])
                fingerprint_tensor = torch.tensor(fingerprint.reshape(1, -1), device=self.device)
                
                # Expand genomic features to match batch size
                mutation_batch = mutation_tensor.unsqueeze(0)
                cnv_batch = cnv_tensor.unsqueeze(0)
                pathway_batch = pathway_tensor.unsqueeze(0)
                
                # Make prediction
                ic50_log, attention = self.model(
                    fingerprint_tensor, mutation_batch, cnv_batch, pathway_batch
                )
                
                # Convert from log scale to IC50 (µM)
                ic50_value = torch.exp(ic50_log).item()
                ic50_predictions[drug_name] = ic50_value
        
        return ic50_predictions
    
    def predict(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make drug response prediction for a single patient
        
        Args:
            patient_data: Dictionary containing patient features
            
        Returns:
            Prediction dictionary with IC50 values and confidence
        """
        # Predict IC50 values
        ic50_predictions = self.predict_drug_responses(patient_data)
        
        # Calculate confidence based on model performance and data quality
        confidence = self._calculate_prediction_confidence(patient_data, ic50_predictions)
        
        return {
            "ic50_values": ic50_predictions,
            "confidence": confidence,
            "r2_score": self.r2_score
        }
    
    def _calculate_prediction_confidence(
        self,
        patient_data: Dict[str, Any],
        ic50_predictions: Dict[str, float]
    ) -> float:
        """
        Calculate prediction confidence based on model performance and data quality
        
        Args:
            patient_data: Patient data dictionary
            ic50_predictions: Predicted IC50 values
            
        Returns:
            Confidence score between 0 and 1
        """
        # Base confidence from model R2 score
        base_confidence = min(max(self.r2_score, 0.3), 0.95)
        
        # Adjust for missing genomic data
        mutations = patient_data.get("mutations", {})
        pathway_scores = patient_data.get("pathway_scores", {})
        
        missing_mutation_ratio = 1.0 - len([g for g in config.DRIVER_GENES[:30] if g in mutations]) / 30.0
        missing_pathway_ratio = 1.0 - len([p for p in config.HALLMARK_PATHWAYS[:50] if p in pathway_scores]) / 50.0
        
        missing_penalty = (missing_mutation_ratio + missing_pathway_ratio) * 0.2
        
        # Adjust for prediction consistency
        ic50_values = list(ic50_predictions.values())
        ic50_std = np.std(ic50_values)
        
        # Very high standard deviation might indicate unreliable predictions
        consistency_penalty = min(ic50_std / 100.0, 0.3)
        
        confidence = base_confidence - missing_penalty - consistency_penalty
        return max(min(confidence, 1.0), 0.1)  # Clamp between 0.1 and 1.0
    
    def train(
        self,
        train_data: pd.DataFrame,
        val_data: Optional[pd.DataFrame] = None,
        drug_col: str = "drug_name",
        ic50_col: str = "ic50"
    ) -> Dict[str, List[float]]:
        """
        Train the drug response predictor
        
        Args:
            train_data: Training dataset with drug responses
            val_data: Validation dataset (optional)
            drug_col: Column name for drug names
            ic50_col: Column name for IC50 values
            
        Returns:
            Training history
        """
        self.logger.info("Starting drug response predictor training")
        
        # Prepare training data
        X_train, y_train = self._prepare_training_data(train_data, drug_col, ic50_col)
        
        # Convert to tensors
        fingerprints_train = torch.tensor(X_train[0], device=self.device)
        mutation_train = torch.tensor(X_train[1], device=self.device)
        cnv_train = torch.tensor(X_train[2], device=self.device)
        pathway_train = torch.tensor(X_train[3], device=self.device)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32, device=self.device)
        
        # Training loop
        self.model.train()
        
        for epoch in range(self.epochs):
            total_loss = 0.0
            num_batches = 0
            
            # Mini-batch training
            for i in range(0, len(y_train_tensor), self.batch_size):
                batch_end = min(i + self.batch_size, len(y_train_tensor))
                
                batch_fingerprints = fingerprints_train[i:batch_end]
                batch_mutation = mutation_train[i:batch_end]
                batch_cnv = cnv_train[i:batch_end]
                batch_pathway = pathway_train[i:batch_end]
                batch_y = y_train_tensor[i:batch_end]
                
                # Forward pass
                ic50_log, attention = self.model(
                    batch_fingerprints, batch_mutation, batch_cnv, batch_pathway
                )
                
                # Calculate loss
                loss = self.criterion(ic50_log.squeeze(), torch.log(batch_y + 1e-10))
                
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
                val_metrics = self.validate(val_data, drug_col, ic50_col)
                self.training_history["val_loss"].append(val_metrics["val_loss"])
                self.training_history["r2_score"].append(val_metrics["r2_score"])
                
                self.logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}, "
                               f"Val Loss = {val_metrics['val_loss']:.4f}, "
                               f"R² = {val_metrics['r2_score']:.4f}")
            elif epoch % 10 == 0:
                self.logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}")
        
        # Final evaluation
        if val_data is not None:
            final_metrics = self.validate(val_data, drug_col, ic50_col)
            self.r2_score = final_metrics["r2_score"]
        
        self.is_trained = True
        self.logger.info("Drug response predictor training completed")
        
        return self.training_history
    
    def _prepare_training_data(
        self,
        data: pd.DataFrame,
        drug_col: str,
        ic50_col: str
    ) -> Tuple[Tuple[np.ndarray, ...], np.ndarray]:
        """Prepare training data from DataFrame"""
        fingerprints = []
        mutations = []
        cnvs = []
        pathways = []
        ic50_values = []
        
        for _, row in data.iterrows():
            drug_name = row[drug_col]
            ic50_value = row[ic50_col]
            
            # Get drug fingerprint
            drug_info = self.drug_database.get(drug_name, {})
            fingerprint = self.calculate_molecular_fingerprint(drug_info.get("smiles", ""))
            
            # Get genomic features (simplified - would extract from DataFrame columns)
            patient_dict = row.to_dict()
            mutation_data, cnv_data, pathway_data = self.prepare_genomic_features(patient_dict)
            
            fingerprints.append(fingerprint)
            mutations.append(mutation_data)
            cnvs.append(cnv_data)
            pathways.append(pathway_data)
            ic50_values.append(ic50_value)
        
        return (
            np.array(fingerprints),
            np.array(mutations),
            np.array(cnvs),
            np.array(pathways)
        ), np.array(ic50_values)
    
    def validate(
        self,
        val_data: pd.DataFrame,
        drug_col: str = "drug_name",
        ic50_col: str = "ic50"
    ) -> Dict[str, float]:
        """
        Validate the model on validation data
        
        Args:
            val_data: Validation dataset
            drug_col: Column name for drug names
            ic50_col: Column name for IC50 values
            
        Returns:
            Validation metrics
        """
        X_val, y_val = self._prepare_training_data(val_data, drug_col, ic50_col)
        
        # Convert to tensors
        fingerprints_val = torch.tensor(X_val[0], device=self.device)
        mutation_val = torch.tensor(X_val[1], device=self.device)
        cnv_val = torch.tensor(X_val[2], device=self.device)
        pathway_val = torch.tensor(X_val[3], device=self.device)
        y_val_tensor = torch.tensor(y_val, dtype=torch.float32, device=self.device)
        
        # Evaluate
        self.model.eval()
        with torch.no_grad():
            ic50_log, attention = self.model(
                fingerprints_val, mutation_val, cnv_val, pathway_val
            )
            
            # Calculate loss
            val_loss = self.criterion(ic50_log.squeeze(), torch.log(y_val_tensor + 1e-10)).item()
            
            # Calculate R² score
            predicted_ic50 = torch.exp(ic50_log).squeeze().cpu().numpy()
            r2 = self._calculate_r2_score(y_val, predicted_ic50)
        
        return {
            "val_loss": val_loss,
            "r2_score": r2
        }
    
    def _calculate_r2_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate R² score"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - (ss_res / ss_tot)
    
    def get_feature_importance(
        self,
        patient_data: Dict[str, Any],
        drug_name: str
    ) -> Dict[str, float]:
        """
        Calculate feature importance for a specific drug prediction
        
        Args:
            patient_data: Patient data dictionary
            drug_name: Name of the drug
            
        Returns:
            Dictionary of feature names to importance scores
        """
        # Prepare data
        mutation_data, cnv_data, pathway_data = self.prepare_genomic_features(patient_data)
        drug_info = self.drug_database.get(drug_name, {})
        fingerprint = self.calculate_molecular_fingerprint(drug_info.get("smiles", ""))
        
        # Convert to tensors with gradients
        fingerprint_tensor = torch.tensor(fingerprint.reshape(1, -1), device=self.device, requires_grad=True)
        mutation_tensor = torch.tensor(mutation_data.reshape(1, -1), device=self.device, requires_grad=True)
        cnv_tensor = torch.tensor(cnv_data.reshape(1, -1), device=self.device, requires_grad=True)
        pathway_tensor = torch.tensor(pathway_data.reshape(1, -1), device=self.device, requires_grad=True)
        
        # Forward pass
        self.model.eval()
        ic50_log, attention = self.model(
            fingerprint_tensor, mutation_tensor, cnv_tensor, pathway_tensor
        )
        
        # Backward pass
        self.model.zero_grad()
        ic50_log.backward()
        
        # Collect gradients
        importance_dict = {}
        
        # Molecular fingerprint importance (summarized)
        fp_grads = fingerprint_tensor.grad.abs().cpu().numpy().flatten()
        importance_dict["molecular_fingerprint"] = float(np.sum(fp_grads))
        
        # Genomic feature importance
        mutation_grads = mutation_tensor.grad.abs().cpu().numpy().flatten()
        for i, gene in enumerate(config.DRIVER_GENES[:30]):
            if i < len(mutation_grads):
                importance_dict[f"mutation_{gene}"] = float(mutation_grads[i])
        
        cnv_grads = cnv_tensor.grad.abs().cpu().numpy().flatten()
        for i, gene in enumerate(config.DRIVER_GENES[:20]):
            if i < len(cnv_grads):
                importance_dict[f"cnv_{gene}"] = float(cnv_grads[i])
        
        pathway_grads = pathway_tensor.grad.abs().cpu().numpy().flatten()
        for i, pathway in enumerate(config.HALLMARK_PATHWAYS[:50]):
            if i < len(pathway_grads):
                importance_dict[f"pathway_{pathway}"] = float(pathway_grads[i])
        
        return importance_dict
    
    def save_model(self, path: str):
        """Save the trained model"""
        model_state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "drug_database": self.drug_database,
            "r2_score": self.r2_score,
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
        self.drug_database = model_state["drug_database"]
        self.r2_score = model_state["r2_score"]
        self.training_history = model_state["training_history"]
        self.is_trained = model_state["is_trained"]
        
        self.logger.info(f"Model loaded from {self.model_path}")
