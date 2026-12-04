#!/bin/bash
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo ""
  echo " Python이 아직 없어요. 설치 페이지를 열게요. 설치 후 이 파일을 다시 더블클릭하세요."
  open "https://www.python.org/downloads/"
  read -p " 엔터를 누르면 닫혀요"
  exit 1
fi
python3 harvest.py "$@"
