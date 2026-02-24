"""
Configuration settings for KAIROS Cancer Intelligence Platform
"""

import os
from typing import Dict, List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class Config(BaseSettings):
    """Configuration for KAIROS platform"""
    
    # Version
    version: str = Field(default="1.0.0", description="KAIROS version")
    
    # Model Configuration
    MODEL_PATH: str = Field(default="models/", description="Path to trained models")
    DEVICE: str = Field(default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    
    # Cancer Subtypes
    CANCER_SUBTYPES: List[str] = Field(
        default=["BRCA", "LUAD", "COAD", "PRAD", "SKCM", "GBM", "OV", "KIRC"]
    )
    
    # Driver Genes
    DRIVER_GENES: List[str] = Field(
        default=[
            "TP53", "KRAS", "EGFR", "PIK3CA", "BRCA1", "BRCA2", "BRAF", 
            "NRAS", "HRAS", "PTEN", "APC", "KIT", "PDGFRA", "RET", "MET",
            "ALK", "ROS1", "NTRK1", "NTRK2", "NTRK3", "FGFR1", "FGFR2",
            "FGFR3", "IDH1", "IDH2", "TERT", "CDKN2A", "SMAD4"
        ]
    )
    
    # Hallmark Pathways (50 pathways)
    HALLMARK_PATHWAYS: List[str] = Field(
        default=[
            "HALLMARK_APOPTOSIS", "HALLMARK_ANGIOGENESIS", "HALLMARK_BETA_CATENIN_SIGNALING",
            "HALLMARK_CELL_CYCLE", "HALLMARK_DNA_REPAIR", "HALLMARK_E2F_TARGETS",
            "HALLMARK_EMT", "HALLMARK_ESTROGEN_RESPONSE_EARLY", "HALLMARK_ESTROGEN_RESPONSE_LATE",
            "HALLMARK_GLYCOLYSIS", "HALLMARK_HYPOXIA", "HALLMARK_IL2_STAT5_SIGNALING",
            "HALLMARK_IL6_JAK_STAT3_SIGNALING", "HALLMARK_INFLAMMATORY_RESPONSE",
            "HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE",
            "HALLMARK_KRAS_SIGNALING_DOWN", "HALLMARK_KRAS_SIGNALING_UP",
            "HALLMARK_MTORC1_SIGNALING", "HALLMARK_MYC_TARGETS_V1", "HALLMARK_MYC_TARGETS_V2",
            "HALLMARK_NOTCH_SIGNALING", "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
            "HALLMARK_P53_PATHWAY", "HALLMARK_PEROXISOME", "HALLMARK_PI3K_AKT_MTOR_SIGNALING",
            "HALLMARK_PROTEIN_SECRETION", "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY",
            "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_UV_RESPONSE_DN",
            "HALLMARK_UV_RESPONSE_UP", "HALLMARK_WNT_BETA_CATENIN_SIGNALING",
            "HALLMARK_APOPTOSIS", "HALLMARK_G2M_CHECKPOINT", "HALLMARK_MITOTIC_SPINDLE",
            "HALLMARK_MYC_TARGETS", "HALLMARK_DNA_REPLICATION", "HALLMARK_UNFOLDED_PROTEIN_RESPONSE",
            "HALLMARK_SPERMATOGENESIS", "HALLMARK_HOEME_METABOLISM", "HALLMARK_XENOBIOTIC_METABOLISM",
            "HALLMARK_COMPLEMENT", "HALLMARK_COAGULATION", "HALLMARK_SREBP_TARGETS",
            "HALLMARK_FATTY_ACID_METABOLISM", "HALLMARK_BILE_ACID_METABOLISM",
            "HALLMARK_ADIPOGENESIS", "HALLMARK_CHOLESTEROL_HOMEOSTASIS", "HALLMARK_PANCREAS_BETA_CELLS"
        ]
    )
    
    # Drug Categories
    CHEMOTHERAPY_DRUGS: List[str] = Field(
        default=[
            "Cisplatin", "Carboplatin", "Oxaliplatin", "Paclitaxel", "Docetaxel",
            "5-Fluorouracil", "Gemcitabine", "Irinotecan", "Etoposide", "Doxorubicin"
        ]
    )
    
    IMMUNOTHERAPY_DRUGS: List[str] = Field(
        default=[
            "Pembrolizumab", "Nivolumab", "Atezolizumab", "Durvalumab", "Avelumab",
            "Ipilimumab", "Tremelimumab"
        ]
    )
    
    TARGETED_DRUGS: List[str] = Field(
        default=[
            "Sotorasib", "Adagrasib", "Erlotinib", "Gefitinib", "Afatinib",
            "Osimertinib", "Crizotinib", "Alectinib", "Brigatinib", "Lorlatinib",
            "Vemurafenib", "Dabrafenib", "Trametinib", "Cobimetinib", "Binimetinib"
        ]
    )
    
    # Clinical Thresholds
    HIGH_RISK_THRESHOLD: float = Field(default=0.7, description="High risk threshold for survival analysis")
    UNCERTAINTY_MARGIN: float = Field(default=0.05, description="Margin for uncertain classifications")
    MIN_CONFIDENCE: float = Field(default=0.6, description="Minimum confidence for recommendations")
    
    # Data Quality
    MISSING_DATA_THRESHOLD: float = Field(default=0.3, description="Maximum allowed missing data ratio")
    MIN_COHORT_SIZE: int = Field(default=50, description="Minimum cohort size for reliable predictions")
    
    # API Settings
    API_HOST: str = Field(default="0.0.0.0")
    API_PORT: int = Field(default=8000)
    API_WORKERS: int = Field(default=4)
    
    # Logging
    LOG_LEVEL: str = Field(default="INFO")
    LOG_FILE: str = Field(default="logs/kairos.log")
    
    # Security
    HIPAA_COMPLIANCE: bool = Field(default=True, description="Enable HIPAA compliance features")
    DATA_RETENTION_DAYS: int = Field(default=365, description="Data retention period in days")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global configuration instance
config = Config()
