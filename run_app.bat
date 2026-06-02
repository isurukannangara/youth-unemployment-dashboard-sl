@echo off
cd /d %~dp0

CALL C:\Users\%USERNAME%\anaconda3\Scripts\activate.bat
CALL conda activate base

streamlit run app.py
pause