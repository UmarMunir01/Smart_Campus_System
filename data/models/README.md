# Trained ANN Model Weights

This directory stores serialized JSON weights for the Smart Campus AI priority prediction models:

- `perceptron_weights.json`: Binary Urgent-vs-Rest Perceptron baseline weights (not used for authorization decisions).
- `mlp_weights.json`: 4-class (`Urgent`, `High`, `Normal`, `Low`) `7-4-3-4` Multi-Layer Perceptron weights.

Regenerate models cleanly with:

```powershell
Remove-Item data\models\*.json -ErrorAction SilentlyContinue
python main.py --train-ann
```

> **Note:** Delete only `*.json` when performing a clean-state regeneration so this `README.md` is preserved.
