# Weather Analytics Application (Lab 14)

End-to-end weather analytics and machine learning app built on the Kaggle `weatherHistory.csv` dataset.

## Repository Contents
- `weather_analytics_app/`: Application code (`app.py`, `main.py`, `core/`, `tests/`, `reports/`, `requirements.txt`)

## Setup & Run
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
python -m streamlit run app.py

## Tests
python -m unittest discover -s tests -v

## Dataset & References
- Dataset: Kaggle `weatherHistory.csv`
- Exploratory analysis & metric verification: Google Colab notebook
- AI / Online Sources Declaration: Mention any AI assistance or reference docs used during development.
