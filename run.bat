@echo off
cd /d %~dp0
venv\Scripts\uvicorn main:app --host 0.0.0.0 --port 7860 --reload
