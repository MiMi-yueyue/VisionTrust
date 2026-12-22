@echo off
rem VisionTrust pure-JDK build (no Maven, no third-party dependencies)
setlocal
set ROOT=%~dp0
if "%JAVA_HOME%"=="" set JAVAC=javac
if not "%JAVA_HOME%"=="" set JAVAC=%JAVA_HOME%\bin\javac
set OUT=%ROOT%out\classes
if not exist "%ROOT%out" mkdir "%ROOT%out"
if not exist "%OUT%" mkdir "%OUT%"
dir /s /b "%ROOT%src\main\java\*.java" > "%ROOT%out\sources.txt"
"%JAVAC%" -encoding UTF-8 -nowarn -d "%OUT%" "@%ROOT%out\sources.txt"
if errorlevel 1 (
  echo [build] FAILED
  exit /b 1
)
echo [build] OK -^> %OUT%
if /i "%1"=="test" java -cp "%OUT%" medfsl.SelfTest
endlocal
