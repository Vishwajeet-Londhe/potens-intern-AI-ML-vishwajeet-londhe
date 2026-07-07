pip install -r requirements.txt

pip list - to verify

pip freeze > requirements.txt

uvicorn app.api.main:app --reload

streamlit run ui/streamlit_app.py