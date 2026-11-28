@echo off
set "ELECTRON_RUN_AS_NODE="
set "CCC_ROOT=%~dp0"
start "" "E:\VSCode\Microsoft VS Code\Code.exe" --new-window "%CCC_ROOT%manuscript" --goto "%CCC_ROOT%manuscript\paper.tex"
start "" "C:\Users\ASUS\AppData\Local\SumatraPDF\SumatraPDF.exe" -reuse-instance "%CCC_ROOT%manuscript\build\paper.pdf"
