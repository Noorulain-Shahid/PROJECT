

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to Python path
sys.path.append(str(Path(__file__).parent / "src"))

try:
    from src.data_loader import DatasetManager
    from src.feature_extraction import AudioFeatureExtractor, extract_features_from_dataset
    from src.model_training import MusicGenreClassifier
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure all required packages are installed: pip install -r requirements.txt")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MusicGenreClassificationPipeline:
    """Complete pipeline for music genre classification."""
    
    def __init__(self, data_dir: str = "data", models_dir: str = "models"):
        """
        Initialize the pipeline.
        
        Args:
            data_dir: Directory containing music data
            models_dir: Directory to save trained models
        """
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        self.dataset_manager = DatasetManager(str(self.data_dir))
        self.feature_extractor = AudioFeatureExtractor()
        self.classifier = MusicGenreClassifier()
        
        logger.info("Music Genre Classification Pipeline initialized")
    
    def setup_dataset(self) -> None:
        """Set up the dataset structure and provide guidance."""
        logger.info("Setting up dataset structure...")
        
        # Create sample dataset structure
        self.dataset_manager.create_sample_dataset_structure()
        
        # Create sample metadata
        self.dataset_manager.create_sample_audio_info()
        
        # Validate current dataset
        genre_counts = self.dataset_manager.validate_dataset_structure()
        
        if sum(genre_counts.values()) == 0:
            logger.info("\n" + "="*60)
            logger.info("DATASET SETUP REQUIRED")
            logger.info("="*60)
            logger.info("No audio files found. Please follow these steps:")
            logger.info("")
            logger.info("1. Download a music dataset:")
            logger.info("   - GTZAN Genre Collection (recommended for beginners)")
            logger.info("   - Free Music Archive (FMA)")
            logger.info("   - Your own music collection")
            logger.info("")
            logger.info("2. Organize files by genre:")
            logger.info("   data/raw/blues/     <- Put blues songs here")
            logger.info("   data/raw/classical/ <- Put classical songs here")
            logger.info("   data/raw/jazz/      <- Put jazz songs here")
            logger.info("   ...and so on")
            logger.info("")
            logger.info("3. Supported formats: .wav, .mp3")
            logger.info("4. Recommended: 30-second clips, 22050 Hz sample rate")
            logger.info("")
            logger.info("After adding files, run: python main.py --extract-features")
            return False
        
        return True
    
    def extract_features(self, force_rebuild: bool = False) -> str:
        """
        Extract features from audio files.
        
        Args:
            force_rebuild: Whether to rebuild features even if they exist
            
        Returns:
            Path to the features CSV file
        """
        features_file = self.data_dir / "processed" / "features.csv"
        
        if features_file.exists() and not force_rebuild:
            logger.info(f"Features file already exists: {features_file}")
            return str(features_file)
        
        logger.info("Extracting features from audio files...")
        
        # Get list of genres
        raw_dir = self.data_dir / "raw"
        genres = [d.name for d in raw_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
        
        if not genres:
            logger.error("No genre directories found in data/raw/")
            return None
        
        # Extract features
        try:
            df = extract_features_from_dataset(
                str(raw_dir),
                str(features_file),
                genres
            )
            
            logger.info(f"Feature extraction complete!")
            logger.info(f"Extracted features for {len(df)} audio files")
            logger.info(f"Features saved to: {features_file}")
            
            return str(features_file)
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            return None
    
    def train_models(self, features_file: str) -> None:
        """
        Train classification models.
        
        Args:
            features_file: Path to the features CSV file
        """
        logger.info("Training classification models...")
        
        try:
            # Load data
            df, X, y = self.classifier.load_data(features_file)
            
            # Train models
            results = self.classifier.train_models(X, y)
            
            # Display results
            logger.info("\nModel Training Results:")
            logger.info("=" * 40)
            for model_name, accuracy in results.items():
                logger.info(f"{model_name.title()}: {accuracy:.4f}")
            
            # Find best model
            best_model = max(results, key=results.get)
            best_accuracy = results[best_model]
            
            logger.info(f"\nBest Model: {best_model.title()} (Accuracy: {best_accuracy:.4f})")
            
            # Save models
            self.classifier.save_models(str(self.models_dir))
            
            logger.info(f"Models saved to: {self.models_dir}")
            
        except Exception as e:
            logger.error(f"Model training failed: {e}")
            raise
    
    def evaluate_models(self, features_file: str) -> None:
        """
        Evaluate trained models with detailed metrics.
        
        Args:
            features_file: Path to the features CSV file
        """
        logger.info("Evaluating models...")
        
        try:
            # Load data
            df, X, y = self.classifier.load_data(features_file)
            
            # Load trained models
            self.classifier.load_models(str(self.models_dir))
            
            # Split data for evaluation
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Preprocess test data
            X_test_scaled, y_test_encoded = self.classifier.preprocess_data(
                X_test, y_test, fit_transformers=False
            )
            
            # Evaluate each model
            for model_name in self.classifier.models.keys():
                self.classifier.evaluate_model(model_name, X_test_scaled, y_test_encoded)
            
        except Exception as e:
            logger.error(f"Model evaluation failed: {e}")
            raise
    
    def predict_genre(self, audio_file: str, model_name: str = None) -> str:
        """
        Predict the genre of a single audio file.
        
        Args:
            audio_file: Path to the audio file
            model_name: Name of the model to use (uses best model if None)
            
        Returns:
            Predicted genre
        """
        try:
            # Load models if not already loaded
            if not self.classifier.is_fitted:
                self.classifier.load_models(str(self.models_dir))
            
            # Extract features from the audio file
            features = self.feature_extractor.extract_all_features(audio_file)
            
            # Use the same feature columns as training data
            if self.classifier.feature_columns is None:
                logger.error("Feature columns not found. Please retrain the models.")
                raise ValueError("Feature columns not available")
            
            # Prepare features in the same order as training
            X_features = []
            for col in self.classifier.feature_columns:
                if col in features:
                    X_features.append(features[col])
                else:
                    logger.warning(f"Feature {col} not found, using 0.0 as default")
                    X_features.append(0.0)
            
            X = [X_features]
            X_scaled = self.classifier.scaler.transform(X)
            
            # Choose model
            if model_name is None:
                # Use the first available model
                model_name = list(self.classifier.models.keys())[0]
            
            if model_name not in self.classifier.models:
                raise ValueError(f"Model {model_name} not found")
            
            model = self.classifier.models[model_name]
            
            # Make prediction
            if model_name == 'neural_network':
                prediction_proba = model.predict(X_scaled)
                prediction_encoded = prediction_proba.argmax(axis=1)[0]
            else:
                prediction_encoded = model.predict(X_scaled)[0]
            
            # Decode prediction
            predicted_genre = self.classifier.label_encoder.inverse_transform([prediction_encoded])[0]
            
            logger.info(f"Predicted genre for {audio_file}: {predicted_genre}")
            return predicted_genre
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    def run_complete_pipeline(self) -> None:
        """Run the complete pipeline from data setup to model training."""
        logger.info("Running complete music genre classification pipeline...")
        
        # Step 1: Setup dataset
        if not self.setup_dataset():
            return
        
        # Step 2: Extract features
        features_file = self.extract_features()
        if not features_file:
            return
        
        # Step 3: Train models
        self.train_models(features_file)
        
        # Step 4: Evaluate models
        self.evaluate_models(features_file)
        
        logger.info("Pipeline completed successfully!")


def main():
    """Main function with command-line interface."""
    parser = argparse.ArgumentParser(description="Music Genre Classification Pipeline")
    
    parser.add_argument("--setup", action="store_true", 
                       help="Setup dataset structure and provide guidance")
    parser.add_argument("--extract-features", action="store_true",
                       help="Extract features from audio files")
    parser.add_argument("--train", action="store_true",
                       help="Train classification models")
    parser.add_argument("--evaluate", action="store_true",
                       help="Evaluate trained models")
    parser.add_argument("--predict", type=str,
                       help="Predict genre for a single audio file")
    parser.add_argument("--model", type=str, default=None,
                       help="Model to use for prediction")
    parser.add_argument("--full-pipeline", action="store_true",
                       help="Run the complete pipeline")
    parser.add_argument("--data-dir", type=str, default="data",
                       help="Directory containing music data")
    parser.add_argument("--models-dir", type=str, default="models",
                       help="Directory to save/load models")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = MusicGenreClassificationPipeline(args.data_dir, args.models_dir)
    
    try:
        if args.setup or len(sys.argv) == 1:
            pipeline.setup_dataset()
        
        elif args.extract_features:
            pipeline.extract_features(force_rebuild=True)
        
        elif args.train:
            features_file = pipeline.data_dir / "processed" / "features.csv"
            if not features_file.exists():
                logger.error("Features file not found. Run --extract-features first.")
                return
            pipeline.train_models(str(features_file))
        
        elif args.evaluate:
            features_file = pipeline.data_dir / "processed" / "features.csv"
            if not features_file.exists():
                logger.error("Features file not found. Run --extract-features first.")
                return
            pipeline.evaluate_models(str(features_file))
        
        elif args.predict:
            if not os.path.exists(args.predict):
                logger.error(f"Audio file not found: {args.predict}")
                return
            genre = pipeline.predict_genre(args.predict, args.model)
            print(f"Predicted genre: {genre}")
        
        elif args.full_pipeline:
            pipeline.run_complete_pipeline()
        
        else:
            parser.print_help()
    
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
