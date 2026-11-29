# Visit with Us — Wellness Tourism Purchase Prediction

End-to-end customer purchase propensity model with dataset validation, reproducible train/test preparation, hyperparameter tuning, MLflow experiment logging, GitHub Actions CI/CD and Streamlit deployment.

## Repository layout
- `data/tourism.csv`: source dataset
- `model_building/data_register.py`: column and target validation
- `model_building/prep.py`: clean, stratified split and CSV workflow artifact
- `model_building/train.py`: preprocessing + Random Forest GridSearchCV, metrics and MLflow logging
- `deployment/app.py`: interactive Streamlit prediction form
- `.github/workflows/pipeline.yml`: automated pipeline

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python model_building/data_register.py
python model_building/prep.py
python model_building/train.py
streamlit run deployment/app.py
```

## GitHub setup
1. Create a GitHub repository and push this project to its `main` branch.
2. In **Settings → Actions → General → Workflow permissions**, enable **Read and write permissions**. The workflow declares `contents: write` and commits the model/report to `main`.
3. Every push to `main` and manual `workflow_dispatch` runs validation, preparation, tuning, evaluation, and model registration. The training job receives split files through a GitHub Actions artifact.
4. Check **Actions → Tourism Purchase Prediction MLOps** for run logs and uploaded metrics.

## Streamlit Community Cloud
Create a new app from the repository. Set the main file path to `deployment/app.py`. The trained file `deployment/best_model.pkl` must exist in the repository; run the GitHub Actions pipeline first and ensure its model commit is pushed. Streamlit installs from the root `requirements.txt`.

## Modeling notes
`CustomerID` and the CSV's `Unnamed: 0` index are excluded. The sklearn pipeline imputes missing values and one-hot encodes categories. Stratified 80/20 split uses seed 42. GridSearchCV tunes Random Forest using cross-validated F1; test metrics include accuracy, precision, recall, F1 and ROC-AUC. MLflow logs the best parameters, metrics and model.

**Responsible use:** Treat predictions as decision support. Avoid discriminatory targeting and validate campaign outcomes and model performance over time.
