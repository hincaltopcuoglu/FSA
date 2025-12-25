# Custom FSA Implementation

This directory contains a custom implementation of the FSA (Feature Selection with Annealing) algorithm with enhanced multiclass support.

## Files

- **fsa_custom.py**: Main implementation of FSA_Multiclass with PyTorch
- **demo_custom.py**: Demo script showing usage for binary and multiclass classification
- **fsa.py**: Original FSA implementation from the repository
- **demo.ipynb**: Original demo notebook

## Custom Implementation Features

### FSA_Multiclass Class

The `FSA_Multiclass` class provides an improved implementation with the following features:

- **Multiclass Support**: Handles both binary and multiclass classification problems
- **GPU Acceleration**: Utilizes CUDA when available for faster computation
- **Gradient Clipping**: Prevents gradient explosion during training
- **Annealing Schedule**: Gradually reduces features during optimization
- **Flexible Interface**: Works with both NumPy arrays and PyTorch tensors

### Parameters

- `k` (int): Target number of features to select
- `mu` (float, default=100): Annealing parameter controlling feature reduction speed
- `s` (float, default=0.0001): L2 regularization parameter
- `Niter` (int, default=300): Number of optimization iterations
- `lr` (float, default=0.01): Learning rate for SGD optimizer

## Usage Example

```python
import torch
from fsa_custom import FSA_Multiclass, select_features_fsa

# Prepare data
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
y_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)

# Select top k features
fsa = FSA_Multiclass(k=20, mu=100, Niter=300)
fsa.fit(X_tensor, y_tensor, device, num_classes=5)

# Get selected feature indices
selected_features = fsa.idx.cpu().numpy()
print(f"Selected features: {selected_features}")

# Or use the high-level function
selected_feature_names = select_features_fsa(X_train, y_train, k=20, num_classes=5)
```

## Running the Demo

```bash
cd Python
python demo_custom.py
```

The demo will run two examples:
1. Binary classification with 100 features → 20 selected
2. Multiclass (5 classes) with 100 features → 25 selected

## Reference

Original FSA algorithm from:
> A. Barbu, Y. She, L. Ding, G. Gramajo. Feature Selection with Annealing for Computer Vision and Big Data Learning. IEEE PAMI, 39, No. 2, 272–286, 2017

## Requirements

- Python 3.7+
- PyTorch
- NumPy
- scikit-learn (for demo only)
