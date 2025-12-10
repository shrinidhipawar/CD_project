#!/bin/bash
echo "AADev Probabilistic Complier Demo"
echo "================================="
echo "Running Circle Model (Reparameterization Path)..."
python3 main.py circle_model.prob --steps 200
echo ""
echo "Running Coin Model (Score Function Path)..."
python3 main.py coin.prob --steps 300
echo ""
echo "Running Mixed Model (Combined)..."
python3 main.py mixed_adev.prob --steps 500
