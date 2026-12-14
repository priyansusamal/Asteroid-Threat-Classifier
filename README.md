#  ASTRA — Asteroid Threat Intelligence Platform

**Explore. Analyse. Predict. Simulate.**

ASTRA (Asteroid Threat Intelligence Platform) is an AI-powered asteroid intelligence and analysis system that combines NASA/JPL data, machine learning, orbital mechanics, and interactive visualisation to study Near-Earth Objects (NEOs) and identify Potentially Hazardous Asteroids (PHAs).

Built with Python and Streamlit, ASTRA provides an integrated environment for asteroid data collection, preprocessing, predictive modelling, orbital simulation, close-approach monitoring, and scientific report generation.

---

##  Overview

Asteroids approaching Earth's orbital neighbourhood are important subjects of astronomical observation and scientific research. Analysing their orbital characteristics and identifying potentially hazardous objects requires reliable astronomical data and computational techniques.

ASTRA brings these capabilities together in one interactive platform.

The system integrates:

- NASA/JPL Small-Body Database (SBDB)
- NASA/JPL Close-Approach Data (CAD)
- NASA/JPL Sentry impact-risk monitoring
- Machine-learning-based PHA classification
- Orbital mechanics and numerical propagation
- Interactive 2D and 3D visualisation
- Automated scientific report generation

**Important scientific distinction:** Potentially Hazardous Asteroid (PHA) classification does not mean an asteroid is predicted to impact Earth. Official impact probabilities must be obtained from dedicated risk-monitoring systems such as NASA/JPL Sentry.

---

##  Key Features

### 1. Mission Control
- Cinematic dashboard interface.
- Overview of asteroid records and known PHA labels.
- Trained-model and model-performance indicators.
- NASA/JPL service connectivity checks.
- Recent classification activity.

### 2. Dataset Lab
- Import custom asteroid datasets through CSV.
- Fetch asteroid catalogue data from NASA/JPL SBDB.
- Validate dataset schemas and required orbital parameters.
- Explore features, data types and statistical summaries.
- Analyse missing values, duplicate records and invalid orbital elements.
- Preprocess, clean and export datasets.
- Train machine-learning experiments directly from the interface.

### 3. Asteroid Analytics
- PHA distribution analysis.
- Orbital parameter distributions.
- Semi-major axis versus eccentricity analysis.
- MOID and absolute magnitude relationships.
- Feature correlation analysis.
- Model-performance comparisons.
- ROC and Precision-Recall curves.
- Confusion matrices and feature importance.
- Individual asteroid predictions and local explanations.

### 4. Machine Learning Engine

ASTRA implements two classification experiments.

| Experiment | Features | Objective |
|---|---|---|
| Experiment A | Orbital features + MOID + H | Classify PHAs using features that include the defining PHA criteria. |
| Experiment B | Orbital features only | Investigate predictive information without MOID and H. |

The implemented algorithms include:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- Support Vector Machine (RBF)
- K-Nearest Neighbours
- XGBoost

Models are evaluated using metrics including:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

The platform also supports model comparison, feature importance, prediction explanations and saved model artifacts.

### 5. Orbital Simulation

**2D Orbital Simulator**
- Visualise asteroid and Earth orbital paths.
- Explore asteroid positions over time.
- Display perihelion and aphelion.
- Inspect orbital parameters.

**3D Solar System Visualisation**
- Interactive 3D asteroid trajectories.
- Animated orbital tracks.
- Multiple asteroid comparisons.
- Earth and Sun visualisation.

**Hypothetical Scenario Simulator**
- Modify orbital elements.
- Apply hypothetical velocity changes (Δv).
- Include optional Earth gravitational perturbation.
- Compare baseline and modified trajectories.
- Examine minimum Earth distance and numerical energy drift.

The numerical propagation module uses SciPy's DOP853 integration method.

### 6. Threat Monitor
- NEO Explorer with asteroid filtering.
- NASA/JPL close-approach queries.
- NASA/JPL Sentry risk-table integration.
- Individual Sentry object lookup.
- PHA classification monitoring.
- Comparison between ML predictions and NASA labels.
- Individual asteroid threat assessment.

### 7. Scientific Report Centre
Generate downloadable reports in:

- PDF
- CSV
- JSON

Available report categories:
- Individual asteroid assessment
- Dataset analysis
- Model evaluation
- Hypothetical simulation results

---

##  Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Scientific Computing | SciPy |
| Data Visualisation | Plotly, Matplotlib |
| Orbital Visualisation | Three.js |
| API Integration | Requests |
| Model Persistence | Joblib |
| Report Generation | ReportLab |
| Testing | Pytest |
| Version Control | Git, GitHub, Git LFS |

---

##  Project Structure

```text
Asteroid-Threat-Classifier/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .gitattributes
│
├── assets/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_model/
│   ├── experiment_a/
│   └── experiment_b/
│
├── reports/
│   ├── model_comparison.csv
│   └── generated/
│
├── scripts/
│
├── src/
│   ├── analytics/
│   ├── data_collection/
│   ├── models/
│   ├── preprocessing/
│   ├── report_generation/
│   ├── simulation/
│   └── ui/
│
└── tests/
```

---

##  Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Internet connection for NASA/JPL API access
- Windows, Linux or macOS

### 1. Clone the repository

```bash
git clone https://github.com/priyansusamal/Asteroid-Threat-Classifier.git

cd Asteroid-Threat-Classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root if you want to use a personal NASA API key.

```env
NASA_API_KEY=YOUR_NASA_API_KEY
```

A NASA API key can be obtained from:

https://api.nasa.gov/

The SBDB, CAD and Sentry integrations use NASA/JPL APIs. The NASA NeoWs feed supports an API key, with a demo-key fallback in the implementation.

Never commit your `.env` file.

### 5. Launch ASTRA

```bash
streamlit run app.py
```

The dashboard will normally open at:

```text
http://localhost:8501
```

---

##  Data Sources

ASTRA integrates publicly available astronomical data services.

| Data Source | Purpose |
|---|---|
| NASA/JPL SBDB | Small-body orbital and physical parameters |
| NASA/JPL CAD | Close-approach information |
| NASA/JPL Sentry | Impact-risk monitoring |
| NASA NeoWs | Near-Earth Object feed |

Official resources:

- [NASA/JPL Small-Body Database](https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html)
- [NASA/JPL CAD API](https://ssd-api.jpl.nasa.gov/doc/cad.html)
- [NASA/JPL Sentry](https://cneos.jpl.nasa.gov/sentry/)
- [NASA Open APIs](https://api.nasa.gov/)

---

##  Running Tests

Run the automated test suite:

```bash
python -m pytest -q tests
```

---

##  Scientific Methodology

ASTRA investigates the relationship between asteroid orbital characteristics and Potentially Hazardous Asteroid classification.

The classification workflow uses orbital and physical parameters such as:

- Semi-major axis (a)
- Eccentricity (e)
- Inclination (i)
- Longitude of ascending node (Ω)
- Argument of perihelion (ω)
- Mean anomaly (M)
- Minimum Orbit Intersection Distance (MOID)
- Absolute magnitude (H)

Experiment A incorporates MOID and H, while Experiment B excludes these two features to investigate classification using orbital parameters alone.

This comparison helps distinguish classification based on defining PHA characteristics from patterns learned using other orbital features.

**Scientific limitations:**

- A PHA classification is not an impact prediction.
- ML classification scores are not impact probabilities.
- Hypothetical orbital simulations are not official collision forecasts.
- Reliable impact-risk assessment requires uncertainty analysis and dedicated orbital-risk systems.

---

##  Future Enhancements

Planned directions for further development include:

- SHAP-based model explainability.
- Prediction confidence calibration.
- Orbital uncertainty propagation.
- Enhanced multi-asteroid encounter analysis.
- Automated dataset refresh and model retraining.
- Advanced asteroid discovery monitoring.
- Model drift monitoring.
- API access for external applications.
- Containerised deployment.

---

##  Author

**Priyansu Samal**

Computer Science and Engineering Student  
SRM Institute of Science and Technology

GitHub: [@priyansusamal](https://github.com/priyansusamal)

---

##  License

A license has not yet been specified for this repository. All rights and usage permissions remain subject to the applicable third-party software, data and asset licenses until a project license is added.

---


