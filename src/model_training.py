
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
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

# Deep Learning imports
try:
    import tensorflow as tf
    from tensorflow import keras
    Sequential = keras.models.Sequential
    Dense = keras.layers.Dense
    Dropout = keras.layers.Dropout
    BatchNormalization = keras.layers.BatchNormalization
    Adam = keras.optimizers.Adam
    EarlyStopping = keras.callbacks.EarlyStopping
    ReduceLROnPlateau = keras.callbacks.ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logging.warning("TensorFlow not available. Deep learning models will be disabled.")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MusicGenreClassifier:
    """Main class for training and evaluating music genre classification models."""
    
    def __init__(self):
        """Initialize the classifier."""
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        self.is_fitted = False
        
    def load_data(self, data_path: str) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Load and preprocess data from CSV file.
        
        Args:
            data_path: Path to the CSV file containing features and labels
            
        Returns:
            Tuple of (dataframe, features, labels)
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
                logger.warning("Found NaN values in features. Filling with mean values.")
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
        
        Args:
            X: Feature matrix
            y: Label array
            fit_transformers: Whether to fit the transformers (True for training data)
            
        Returns:
            Tuple of (scaled_features, encoded_labels)
        """
        if fit_transformers:
            X_scaled = self.scaler.fit_transform(X)
            y_encoded = self.label_encoder.fit_transform(y)
        else:
            X_scaled = self.scaler.transform(X)
            y_encoded = self.label_encoder.transform(y)
            
        return X_scaled, y_encoded
    
    def create_traditional_models(self) -> Dict[str, Any]:
        """
        Create traditional machine learning models.
        
        Returns:
            Dictionary of model instances
        """
        models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'svm': SVC(kernel='rbf', random_state=42),
            'knn': KNeighborsClassifier(n_neighbors=5),
            'naive_bayes': GaussianNB()
        }
        return models
    
    def create_neural_network(self, input_dim: int, num_classes: int) -> Any:
        """
        Create a neural network model using TensorFlow/Keras.
        
        Args:
            input_dim: Number of input features
            num_classes: Number of output classes
            
        Returns:
            Compiled Keras model
        """
        if not TENSORFLOW_AVAILABLE:
            logger.error("TensorFlow not available. Cannot create neural network.")
            return None
            
        model = Sequential([
            Dense(256, activation='relu', input_shape=(input_dim,)),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(32, activation='relu'),
            Dropout(0.2),
            
            Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_models(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> Dict[str, float]:
        """
        Train all models and return their performance.
        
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
        
        # Train traditional models
        traditional_models = self.create_traditional_models()
        
        for name, model in traditional_models.items():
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
        
        # Train neural network
        if TENSORFLOW_AVAILABLE:
            logger.info("Training neural network...")
            try:
                nn_model = self.create_neural_network(X_train_scaled.shape[1], len(np.unique(y_train_encoded)))
                
                callbacks = [
                    EarlyStopping(patience=10, restore_best_weights=True),
                    ReduceLROnPlateau(patience=5, factor=0.5)
                ]
                
                history = nn_model.fit(
                    X_train_scaled, y_train_encoded,
                    validation_data=(X_test_scaled, y_test_encoded),
                    epochs=100,
                    batch_size=32,
                    callbacks=callbacks,
                    verbose=1
                )
                
                nn_accuracy = nn_model.evaluate(X_test_scaled, y_test_encoded, verbose=0)[1]
                self.models['neural_network'] = nn_model
                results['neural_network'] = nn_accuracy
                
                logger.info(f"Neural network accuracy: {nn_accuracy:.4f}")
                
            except Exception as e:
                logger.error(f"Error training neural network: {e}")
        
        return results
    
    def evaluate_model(self, model_name: str, X_test: np.ndarray, y_test: np.ndarray) -> None:
        """
        Evaluate a specific model and print detailed results.
        
        Args:
            model_name: Name of the model to evaluate
            X_test: Test features
            y_test: Test labels
        """
        if model_name not in self.models:
            logger.error(f"Model {model_name} not found.")
            return
        
        model = self.models[model_name]
        
        if model_name == 'neural_network' and TENSORFLOW_AVAILABLE:
            y_pred_proba = model.predict(X_test)
            y_pred = np.argmax(y_pred_proba, axis=1)
        else:
            y_pred = model.predict(X_test)
        
        # Print classification report
        print(f"\n{model_name.upper()} Classification Report:")
        print("=" * 50)
        print(classification_report(y_test, y_pred, target_names=self.label_encoder.classes_))
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_test, y_pred, model_name)
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
        """
        Plot confusion matrix for model predictions.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
        """
        cm = confusion_matrix(y_true, y_pred)
        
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
        
        Args:
            save_dir: Directory to save models
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        for name, model in self.models.items():
            if name == 'neural_network' and TENSORFLOW_AVAILABLE:
                model.save(os.path.join(save_dir, f'{name}.h5'))
            else:
                joblib.dump(model, os.path.join(save_dir, f'{name}.pkl'))
        
        # Save preprocessors and feature columns
        joblib.dump(self.scaler, os.path.join(save_dir, 'scaler.pkl'))
        joblib.dump(self.label_encoder, os.path.join(save_dir, 'label_encoder.pkl'))
        joblib.dump(self.feature_columns, os.path.join(save_dir, 'feature_columns.pkl'))
        
        logger.info(f"Models saved to {save_dir}")
    
    def load_models(self, save_dir: str) -> None:
        """
        Load trained models from disk.
        
        Args:
            save_dir: Directory containing saved models
        """
        import os
        
        try:
            # Load preprocessors and feature columns
            self.scaler = joblib.load(os.path.join(save_dir, 'scaler.pkl'))
            self.label_encoder = joblib.load(os.path.join(save_dir, 'label_encoder.pkl'))
            
            # Load feature columns if available
            feature_columns_file = os.path.join(save_dir, 'feature_columns.pkl')
            if os.path.exists(feature_columns_file):
                self.feature_columns = joblib.load(feature_columns_file)
            else:
                logger.warning("Feature columns file not found. This may cause prediction issues.")
            
            # Load traditional models
            for model_file in os.listdir(save_dir):
                if model_file.endswith('.pkl') and model_file not in ['scaler.pkl', 'label_encoder.pkl', 'feature_columns.pkl']:
                    model_name = model_file.replace('.pkl', '')
                    self.models[model_name] = joblib.load(os.path.join(save_dir, model_file))
            
            # Load neural network
            if TENSORFLOW_AVAILABLE and os.path.exists(os.path.join(save_dir, 'neural_network.h5')):
                self.models['neural_network'] = tf.keras.models.load_model(
                    os.path.join(save_dir, 'neural_network.h5')
                )
            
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
    if TENSORFLOW_AVAILABLE:
        print("- Neural Network (Deep Learning)")
    print("\nTo use this module:")
    print("1. Ensure you have extracted features using feature_extraction.py")
    print("2. Load data with classifier.load_data('path/to/features.csv')")
    print("3. Train models with classifier.train_models(X, y)")
    print("4. Save models with classifier.save_models('models/')")
