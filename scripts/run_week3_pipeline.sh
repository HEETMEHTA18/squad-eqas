#!/bin/bash
set -e

# Run the generator script for Week 3
echo "Running Week 3 Transformer Fine-tuning script..."
venv/bin/python scripts/generate_week3_outputs.py
echo "Week 3 pipeline execution complete."
