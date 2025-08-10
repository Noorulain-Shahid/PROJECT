
"""
Music Genre Classification Model Training Module (Simplified)

This module provides a simple interface for training and evaluating 
machine learning models for music genre classification.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import logging
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MusicGenreClassifier:
    """Simple class for music genre classification."""
    
    def __init__(self):
        """Initialize the classifier with basic models."""
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        self.is_fitted = False
        
    def load_data(self, data_path: str) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Load and preprocess data from CSV file.
        """
        try:
            df = pd.read_csv(data_path)
            logger.info(f"Loaded data with shape: {df.shape}")
            
            # Remove non-feature columns
            feature_cols = [col for col in df.columns 
                          if col not in ['genre', 'file_path', 'filename']]
            
            X = df[feature_cols].values
            y = df['genre'].values
            
            # Handle missing values
            if np.isnan(X).any():
                logger.warning("Found NaN values. Filling with mean values.")
                X = pd.DataFrame(X).fillna(pd.DataFrame(X).mean()).values
            
            self.feature_columns = feature_cols
            logger.info(f"Using {len(feature_cols)} features for classification")
            
            return df, X, y
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def preprocess_data(self, X: np.ndarray, y: np.ndarray, fit_transformers: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess features and labels.
        """
        if fit_transformers:
            X_scaled = self.scaler.fit_transform(X)
            y_encoded = self.label_encoder.fit_transform(y)
        else:
            X_scaled = self.scaler.transform(X)
            y_encoded = self.label_encoder.transform(y)
            
        return X_scaled, y_encoded
    
    def create_models(self) -> Dict[str, Any]:
        """
        Create simple machine learning models.
        """
        models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'svm': SVC(kernel='rbf', random_state=42),
            'knn': KNeighborsClassifier(n_neighbors=5),
            'naive_bayes': GaussianNB()
        }
        return models
    
    def train_models(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> Dict[str, float]:
        """
        Train multiple models for music genre classification.
        
        Args:
            X: Feature matrix
            y: Label array
            test_size: Proportion of data to use for testing
            
        Returns:
            Dictionary of model accuracies
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Preprocess data
        X_train_scaled, y_train_encoded = self.preprocess_data(X_train, y_train, fit_transformers=True)
        X_test_scaled, y_test_encoded = self.preprocess_data(X_test, y_test, fit_transformers=False)
        
        self.is_fitted = True
        results = {}
        
        # Train models
        models_to_train = self.create_models()
        
        for name, model in models_to_train.items():
            logger.info(f"Training {name}...")
            
            try:
                model.fit(X_train_scaled, y_train_encoded)
                y_pred = model.predict(X_test_scaled)
                accuracy = accuracy_score(y_test_encoded, y_pred)
                
                self.models[name] = model
                results[name] = accuracy
                
                logger.info(f"{name} accuracy: {accuracy:.4f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
        
        return results
    
    def evaluate_model(self, model_name: str, X_test: np.ndarray, y_test: np.ndarray) -> None:
        """
        Evaluate a model and show results.
        """
        if model_name not in self.models:
            logger.error(f"Model {model_name} not found.")
            return
        
        model = self.models[model_name]
        y_pred = model.predict(X_test)
        
        # Print classification report
        print(f"\n{model_name.upper()} Classification Report:")
        print("=" * 50)
        print(classification_report(y_test, y_pred, target_names=self.label_encoder.classes_))
        
        # Plot confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title(f'Confusion Matrix - {model_name.title()}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()
    
    def save_models(self, save_dir: str) -> None:
        """
        Save trained models to disk.
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        for name, model in self.models.items():
            joblib.dump(model, os.path.join(save_dir, f'{name}.pkl'))
        
        # Save preprocessors and feature columns
        joblib.dump(self.scaler, os.path.join(save_dir, 'scaler.pkl'))
        joblib.dump(self.label_encoder, os.path.join(save_dir, 'label_encoder.pkl'))
        joblib.dump(self.feature_columns, os.path.join(save_dir, 'feature_columns.pkl'))
        
        logger.info(f"Models saved to {save_dir}")
    
    def load_models(self, save_dir: str) -> None:
        """
        Load trained models from disk.
        """
        import os
        
        try:
            # Load preprocessors and feature columns
            self.scaler = joblib.load(os.path.join(save_dir, 'scaler.pkl'))
            self.label_encoder = joblib.load(os.path.join(save_dir, 'label_encoder.pkl'))
            
            # Load feature columns
            feature_columns_file = os.path.join(save_dir, 'feature_columns.pkl')
            if os.path.exists(feature_columns_file):
                self.feature_columns = joblib.load(feature_columns_file)
            else:
                logger.warning("Feature columns file not found. This may cause prediction issues.")
            
            # Load models
            for model_file in os.listdir(save_dir):
                if model_file.endswith('.pkl') and model_file not in ['scaler.pkl', 'label_encoder.pkl', 'feature_columns.pkl']:
                    model_name = model_file.replace('.pkl', '')
                    self.models[model_name] = joblib.load(os.path.join(save_dir, model_file))
            
            self.is_fitted = True
            logger.info(f"Models loaded from {save_dir}")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise


if __name__ == "__main__":
    # Example usage
    classifier = MusicGenreClassifier()
    
    print("Music Genre Classification Model Training Module")
    print("=" * 50)
    print("Available models:")
    print("- Random Forest")
    print("- Support Vector Machine (SVM)")
    print("- K-Nearest Neighbors (KNN)")
    print("- Naive Bayes")
    print("\nTo use this module:")
    print("1. Ensure you have extracted features using feature_extraction.py")
    print("2. Load data with classifier.load_data('path/to/features.csv')")
    print("3. Train models with classifier.train_models(X, y)")
    print("4. Save models with classifier.save_models('models/')")
