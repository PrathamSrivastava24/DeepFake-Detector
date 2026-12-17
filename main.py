import runpy
from pathlib import Path

# Entrypoint alias: running `streamlit run main.py` launches the full DeepFake Detector app.
app_path = Path(__file__).resolve().with_name("webapp.py")
runpy.run_path(str(app_path), run_name="__main__")
