"""
Demo script for FSA_Multiclass feature selection
Shows usage examples for both binary and multiclass classification
"""

import torch
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import sys
sys.path.append('.')
from fsa_custom import FSA_Multiclass, select_features_fsa


def demo_binary_classification():
    """Demo for binary classification"""
    print("=" * 60)
    print("BINARY CLASSIFICATION DEMO")
    print("=" * 60)
    
    # Generate synthetic binary dataset
    X, y = make_classification(
        n_samples=500, 
        n_features=100, 
        n_informative=10, 
        n_redundant=20,
        n_classes=2,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"Dataset: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    
    # Feature selection with FSA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    k = 20  # Select 20 features
    print(f"\nSelecting top {k} features with FSA...")
    
    X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
    
    fsa = FSA_Multiclass(k=k, mu=100, Niter=300)
    fsa.fit(X_tensor, y_tensor, device, num_classes=2)
    
    selected_features = fsa.idx.cpu().numpy()
    print(f"Selected features: {selected_features}")
    
    # Train classifier on selected features
    X_train_selected = X_train[:, selected_features]
    X_test_selected = X_test[:, selected_features]
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_selected, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test_selected)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\nAccuracy with {k} selected features: {acc:.4f}")
    
    # Compare with all features
    clf_all = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_all.fit(X_train, y_train)
    y_pred_all = clf_all.predict(X_test)
    acc_all = accuracy_score(y_test, y_pred_all)
    
    print(f"Accuracy with all {X_train.shape[1]} features: {acc_all:.4f}")
    print()


def demo_multiclass_classification():
    """Demo for multiclass classification"""
    print("=" * 60)
    print("MULTICLASS CLASSIFICATION DEMO")
    print("=" * 60)
    
    # Generate synthetic multiclass dataset
    X, y = make_classification(
        n_samples=500, 
        n_features=100, 
        n_informative=15, 
        n_redundant=25,
        n_classes=5,  # 5 classes
        n_clusters_per_class=1,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print(f"Dataset: {X_train.shape[0]} samples, {X_train.shape[1]} features, 5 classes")
    
    # Feature selection with FSA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    k = 25  # Select 25 features
    print(f"\nSelecting top {k} features with FSA...")
    
    X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
    
    fsa = FSA_Multiclass(k=k, mu=100, Niter=300)
    fsa.fit(X_tensor, y_tensor, device, num_classes=5)
    
    selected_features = fsa.idx.cpu().numpy()
    print(f"Selected features: {selected_features}")
    
    # Train classifier on selected features
    X_train_selected = X_train[:, selected_features]
    X_test_selected = X_test[:, selected_features]
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_selected, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test_selected)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\nAccuracy with {k} selected features: {acc:.4f}")
    
    # Compare with all features
    clf_all = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_all.fit(X_train, y_train)
    y_pred_all = clf_all.predict(X_test)
    acc_all = accuracy_score(y_test, y_pred_all)
    
    print(f"Accuracy with all {X_train.shape[1]} features: {acc_all:.4f}")
    print()


if __name__ == "__main__":
    demo_binary_classification()
    demo_multiclass_classification()
    print("=" * 60)
    print("DEMO COMPLETED")
    print("=" * 60)
