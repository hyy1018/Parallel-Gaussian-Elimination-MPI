@echo off
cd /d "%~dp0"
del results_mpi.csv 2>nul
for %%p in (1 2 4 8 16) do (echo 1& echo 2) | "%MSMPI_BIN%mpiexec.exe" -n %%p x64\Release\mpi.exe
pause
