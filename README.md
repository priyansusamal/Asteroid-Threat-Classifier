# ASTRA — Asteroid Threat Intelligence & Research Platform

## Run
```bash
pip install -r requirements.txt
# 1. get data: put your cleaned CSV at data/processed/asteroids_clean.csv  (columns: pdes, full_name, a,e,i,om,w,ma,n,q,ad,per,moid,H,epoch,pha[Y/N or 1/0])
#    or use Dataset Lab -> NASA datasets to download from JPL SBDB
# 2. train (Phase 1)
python -m src.models.train --data data/processed/asteroids_clean.csv      # add --fast for a quick run
# 3. launch the app
streamlit run app.py
# tests
pytest -q tests
```
Models/metrics land in `models/` and `reports/model_comparison.csv`. PDF reports are written to `reports/generated/`.

## Scientific notes
* Experiment A (orbit + MOID + H) mostly reproduces the NASA PHA definition (MOID<=0.05 AU, H<=22). Experiment B drops MOID and H.
* Stratified split before fitting; imputer/scaler inside the Pipeline; thresholds tuned out-of-fold on train only.
* Simulator = Sun + Earth perturbation, DOP853 integration. Not an impact predictor.
