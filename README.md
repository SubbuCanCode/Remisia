# KAIROS — Cancer Intelligence Platform

**Clinical AI Assistant for Oncology**

Multi-task clinical AI platform for cancer intelligence. Leverages genomics, medical imaging, and EHR data to predict cancer subtypes, recommend treatments, model drug response, and forecast patient survival — delivering every prediction with full explainability for oncologist trust.

## 🎯 Mission

KAIROS is an advanced clinical AI assistant built to support oncologists and cancer researchers in understanding, predicting, and managing cancer outcomes. We operate as a decision-support intelligence — every output we produce is a signal to be reviewed, challenged, and validated by qualified clinical professionals.

## ⚡ Core Capabilities

### 1. **Survival & Prognosis Analysis** (DeepSurv)
- Neural Cox proportional hazards model
- Log-hazard ratio estimation with risk stratification
- Kaplan-Meier curve interpretation
- C-index confidence metrics

### 2. **Cancer Subtype Detection** (Multimodal Classifier)
- 8 major cancer subtypes: BRCA, LUAD, COAD, PRAD, SKCM, GBM, OV, KIRC
- Multimodal data fusion (mutations, CNV, RNA pathways, clinical)
- Uncertainty detection and confidence scoring
- Top-3 probability distributions

### 3. **Drug Response Prediction** (Molecular Fingerprinting)
- IC50 predictions for chemotherapy, immunotherapy, and targeted agents
- Molecular fingerprint encoding with graph neural networks
- Ranked drug sensitivity with molecular rationale
- Clinical context interpretation

### 4. **Treatment Recommendation** (Conservative Q-Learning)
- Evidence-based treatment protocol ranking
- Q-value confidence estimation
- Clinical rationale generation
- NCCN guideline integration

## 🏗️ Architecture

```
kairos/
├── core/                   # Core KAIROS engine
│   ├── kairos.py          # Main Kairos class
│   └── config.py          # Configuration management
├── models/                 # ML models
│   ├── survival/          # DeepSurv survival analysis
│   ├── subtype/           # Cancer subtype classifier
│   ├── drug_response/     # Drug response predictor
│   └── treatment/         # Treatment recommender
├── api/                    # FastAPI REST endpoints
│   ├── main.py            # Main API application
│   └── schemas.py         # Pydantic data models
├── utils/                  # Utilities
│   ├── explainability.py  # Model explainability
│   ├── data_processing.py # Data preprocessing
│   └── validation.py      # Data validation
└── tests/                  # Comprehensive test suite
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/kairos.git
cd kairos

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from kairos import Kairos

# Initialize KAIROS
kairos = Kairos()

# Prepare patient data
patient_data = {
    "clinical": {
        "age": 65,
        "sex": "male",
        "stage": "III",
        "ecog_score": 1,
        "tumor_size": 4.5,
        "lymph_nodes": 2
    },
    "genomic": {
        "mutations": {
            "TP53": "mutated",
            "KRAS": "wild-type",
            "EGFR": "wild-type"
        },
        "pathway_scores": {
            "HALLMARK_P53_PATHWAY": 0.8,
            "HALLMARK_DNA_REPAIR": -0.3
        }
    }
}

# Comprehensive analysis
result = kairos.analyze_survival(patient_data)
print(f"Risk Group: {result.risk_group}")
print(f"Log-Hazard Ratio: {result.log_hazard_ratio:.2f}")

# Format clinical response
response = kairos.format_response(result, "survival")
print(response)
```

### API Server

```bash
# Start the API server
python -m kairos.api.main

# Or with uvicorn directly
uvicorn kairos.api.main:app --host 0.0.0.0 --port 8000
```

### API Usage

```bash
# Health check
curl http://localhost:8000/health

# Comprehensive analysis
curl -X POST http://localhost:8000/analyze/comprehensive \
  -H "Content-Type: application/json" \
  -d @patient_data.json
```

## 📊 Data Requirements

### Clinical Data
- Age, sex, cancer stage (I-IV)
- ECOG performance status (0-4)
- Tumor size, lymph node involvement
- Laboratory values (hemoglobin, WBC, platelets, creatinine)

### Genomic Data
- **Somatic mutations**: TP53, KRAS, EGFR, PIK3CA, BRCA1/2, BRAF, etc.
- **Copy number variation**: Amplifications and deletions
- **RNA pathway scores**: 50 hallmark pathways (MSigDB)

### Treatment History
- Prior therapies and responses
- Treatment toxicities
- Line of therapy

## 🧪 Model Performance

| Model | Metric | Performance |
|-------|--------|-------------|
| DeepSurv | C-index | 0.75-0.85 |
| Subtype Classifier | Accuracy | 0.80-0.90 |
| Drug Response | R² | 0.60-0.75 |
| Treatment Recommender | Success Rate | 0.70-0.85 |

*Performance varies by cancer type and data quality*

## 🔬 Explainability

KAIROS provides multiple explainability methods:

- **Gradient-based importance**: Feature attribution for individual predictions
- **SHAP values**: Model-agnostic explanations
- **LIME**: Local interpretable explanations
- **Clinical rationales**: Translated model outputs for clinical context

```python
# Get feature importance
importance = kairos.survival_model.get_feature_importance(patient_data)
print("Top features:", list(importance.keys())[:5])
```

## 🛡️ Safety & Compliance

### Clinical Boundaries
- **Never diagnoses** - Provides probabilistic signals only
- **Never prescribes** - Ranks treatment options for clinical review
- **Never overrides** clinical judgment
- **Never speculates** beyond training data
- **Never suppresses** uncertainty
- **Never discusses** identifiable patients

### HIPAA Compliance
- PHI detection and anonymization
- Data retention policies
- Secure API authentication
- Audit logging

### Data Quality
- Missing data threshold: 30%
- Minimum cohort size: 50 patients
- Uncertainty margin: 5%
- Confidence thresholds: 60%

## 📚 Examples

### Example 1: Lung Cancer Patient

```python
patient_luad = {
    "clinical": {
        "age": 68, "sex": "male", "stage": "IIIB", "ecog_score": 1,
        "tumor_size": 5.2, "lymph_nodes": 3, "metastatic_sites": 0,
        "smoking_status": 2  # Current smoker
    },
    "genomic": {
        "mutations": {
            "TP53": "mutated",
            "KRAS": "G12C",  # Actionable mutation
            "EGFR": "wild-type",
            "STK11": "mutated"
        },
        "pathway_scores": {
            "HALLMARK_KRAS_SIGNALING_UP": 0.9,
            "HALLMARK_P53_PATHWAY": 0.7,
            "HALLMARK_DNA_REPAIR": -0.2
        }
    }
}

# Get comprehensive analysis
survival = kairos.analyze_survival(patient_luad)
subtype = kairos.detect_subtype(patient_luad)
drugs = kairos.predict_drug_response(patient_luad)
treatment = kairos.recommend_treatment(patient_luad)

print(f"Predicted subtype: {subtype.predicted_subtype}")
print(f"Top drug: {drugs.ranked_drugs[0][0]} (IC50: {drugs.ranked_drugs[0][1]:.2f} µM)")
print(f"Recommended treatment: {treatment.ranked_treatments[0][0]}")
```

**Expected Output:**
```
Predicted subtype: LUAD
Top drug: Sotorasib (IC50: 0.35 µM)
Recommended treatment: KRAS G12C inhibitor
```

### Example 2: Breast Cancer Patient

```python
patient_brca = {
    "clinical": {
        "age": 52, "sex": "female", "stage": "IIA", "ecog_score": 0,
        "tumor_size": 2.8, "lymph_nodes": 1, "metastatic_sites": 0,
        "family_history": 1
    },
    "genomic": {
        "mutations": {
            "BRCA1": "mutated",
            "TP53": "wild-type",
            "PIK3CA": "mutated"
        },
        "cnv": {
            "MYC": 3.2,  # Amplification
            "CDKN2A": -2.1  # Deletion
        },
        "pathway_scores": {
            "HALLMARK_ESTROGEN_RESPONSE_LATE": 0.8,
            "HALLMARK_DNA_REPAIR": -0.6
        }
    }
}
```

## 🧪 Testing

```bash
# Run all tests
pytest kairos/tests/

# Run specific test suite
pytest kairos/tests/test_core.py

# Run with coverage
pytest --cov=kairos kairos/tests/

# Run API tests
pytest kairos/tests/test_api.py
```

## 📖 API Documentation

- **Interactive Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI Schema**: http://localhost:8000/openapi.json

### Key Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/analyze/comprehensive` | Complete patient analysis |
| POST | `/analyze/survival` | Survival analysis only |
| POST | `/analyze/subtype` | Cancer subtype detection |
| POST | `/analyze/drug-response` | Drug response prediction |
| POST | `/analyze/treatment` | Treatment recommendation |
| POST | `/validate` | Data validation |
| POST | `/explain/features/{type}` | Feature importance |
| GET | `/health` | Service health check |

## 🔧 Configuration

Key configuration options in `kairos/core/config.py`:

```python
# Model paths
MODEL_PATH = "models/"

# Clinical thresholds
HIGH_RISK_THRESHOLD = 0.7
UNCERTAINTY_MARGIN = 0.05
MIN_CONFIDENCE = 0.6

# Data quality
MISSING_DATA_THRESHOLD = 0.3
MIN_COHORT_SIZE = 50

# API settings
API_HOST = "0.0.0.0"
API_PORT = 8000
API_WORKERS = 4
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest pytest-cov black ruff mypy

# Run code formatting
black kairos/
ruff check kairos/

# Run type checking
mypy kairos/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **TCGA** (The Cancer Genome Atlas) - Genomic and outcomes data
- **SEER** (NCI) - Population-level survival data  
- **MIMIC-IV** (PhysioNet) - EHR treatment records
- **GDSC** (Sanger Institute) - Drug sensitivity profiles
- **MSigDB** - Hallmark pathway gene sets

## ⚠️ Disclaimer

KAIROS is a clinical decision support tool intended for use by qualified oncology professionals. It does not constitute medical advice, diagnosis, or treatment. All outputs must be reviewed by a licensed clinician before any clinical action is taken.

KAIROS complies with HIPAA de-identification standards — do not input identifiable patient information.

## 📞 Support

- **Documentation**: [Full documentation](https://kairos-docs.example.com)
- **Issues**: [GitHub Issues](https://github.com/your-org/kairos/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-org/kairos/discussions)
- **Email**: kairos-support@example.com

---

**Version**: 1.0.0  
**Last Updated**: 2024-02-24  
**Citation**: If you use KAIROS in your research, please cite our work.
