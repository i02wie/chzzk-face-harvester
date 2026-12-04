@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo.
  echo  Python이 아직 없어요. 설치 페이지를 열게요.
  echo  설치 첫 화면에서 "Add python.exe to PATH" 를 꼭 체크한 뒤 설치하고,
  echo  이 파일을 다시 더블클릭하세요.
  start "" https://www.python.org/downloads/
  pause
  exit /b
)
%PY% harvest.py %*
pause
