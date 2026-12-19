# Weather Analytics Application (Lab 14)

End-to-end weather analytics and machine learning app built on the Kaggle `weatherHistory.csv` dataset.

## Project Structure
- `core/`: Data loading, cleaning, feature engineering, model training, and reporting modules
- `app.py`: Streamlit web UI (filtering, charts, regression/classification training, CSV export)
- `main.py`: CLI entry point for batch pipeline execution
- `tests/`: Unit tests (`unittest`)
- `reports/`: App screenshots and generated summary outputs

## Setup & Run
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
python -m streamlit run app.py