@echo off
cd /d "%~dp0"

if not exist "tmp_checkpoint\best_model.keras" (
    echo Trained model not found. Preparing dataset and training model...
    python prepare_and_train.py
    if errorlevel 1 (
        echo Training failed. Please check Python dependencies with: pip install -r requirements.txt
        pause
        exit /b 1
    )
)

echo Starting DeepFake Detector Web App...
python -m streamlit run webapp.py
pause
