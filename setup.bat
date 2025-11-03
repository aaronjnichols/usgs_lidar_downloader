@echo off
echo ========================================
echo USGS LiDAR Downloader Setup Script
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo Python found:
python --version
echo.

REM Create virtual environment
echo Creating virtual environment...
if exist "venv" (
    echo Virtual environment already exists. Removing old one...
    rmdir /s /q venv
)

python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)

echo Virtual environment created successfully.
echo.

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo Virtual environment activated.
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip
echo.

REM Install requirements
echo Installing dependencies from requirements.txt...
if not exist "requirements.txt" (
    echo ERROR: requirements.txt not found
    pause
    exit /b 1
)

pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo WARNING: Some packages may have failed to install.
    echo This is common with geospatial libraries on Windows.
    echo.
    echo RECOMMENDED SOLUTION:
    echo 1. Install Anaconda or Miniconda
    echo 2. Create conda environment: conda create -n usgs_lidar python=3.9
    echo 3. Activate environment: conda activate usgs_lidar  
    echo 4. Install geospatial packages: conda install -c conda-forge geopandas rasterio
    echo 5. Install remaining packages: pip install requests scikit-image
    echo.
    pause
    exit /b 1
)

echo.
echo ========================================
echo Setup completed successfully!
echo ========================================
echo.
echo To use the USGS LiDAR Downloader:
echo 1. Activate the virtual environment: venv\Scripts\activate.bat
echo 2. Run the script: python usgs_lidar_downloader.py --aoi your_area.shp --out output_folder
echo.
echo Example usage:
echo python usgs_lidar_downloader.py --aoi study_area.shp --out dem_output --interval 2.0 --verbose
echo.
echo Press any key to exit...
pause >nul

