#!/bin/bash
set -e

echo "=== Installing Montreal Forced Aligner ==="

# MFA requires conda/mamba for optimal installation
# Check if conda is available
if command -v conda &> /dev/null; then
    echo "✓ Conda found"
    
    # Create a dedicated MFA environment
    conda create -n aligner -c conda-forge montreal-forced-aligner -y
    
    # Activate and download models
    eval "$(conda shell.bash hook)"
    conda activate aligner
    
    # Download English acoustic model and dictionary
    mfa model download acoustic english_us_arpa
    mfa model download dictionary english_us_arpa
    
    echo "✓ MFA installed successfully in 'aligner' conda environment"
    echo "  Usage: conda activate aligner && mfa align ..."
    
else
    echo "⚠ Conda not found. Installing MFA via pip (less stable)..."
    
    # Pip installation (may have dependency issues)
    pip install montreal-forced-aligner
    
    # Download models
    mfa model download acoustic english_us_arpa
    mfa model download dictionary english_us_arpa
    
    echo "✓ MFA installed via pip"
fi

echo ""
echo "=== Testing MFA installation ==="
mfa version || echo "⚠ MFA command not found in PATH"
