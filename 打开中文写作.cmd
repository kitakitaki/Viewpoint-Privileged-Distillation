@echo off
set "ELECTRON_RUN_AS_NODE="
set "CCC_ROOT=%~dp0"
start "" "E:\VSCode\Microsoft VS Code\Code.exe" --new-window "%CCC_ROOT%manuscript\chinese" --goto "%CCC_ROOT%manuscript\chinese\paper_zh.tex"
start "" "C:\Users\ASUS\AppData\Local\SumatraPDF\SumatraPDF.exe" -reuse-instance "%CCC_ROOT%manuscript\chinese\build\paper_zh.pdf"
