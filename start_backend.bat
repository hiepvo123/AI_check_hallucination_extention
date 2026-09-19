@echo off
title Thesis Local Agent - localhost:8000
cd /d "%~dp02_Local_Edge_Node"
echo ============================================
echo  Dang khoi dong Local Edge Node (local_agent.py)
echo  URL: http://localhost:8000
echo  Swagger UI: http://localhost:8000/docs
echo  DUNG cua so nay de tat server.
echo ============================================
python local_agent.py
pause
