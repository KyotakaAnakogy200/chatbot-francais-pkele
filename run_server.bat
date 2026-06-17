@echo off
cd /d "%~dp0"
python -u app.py > server.log 2> server.err
