# Music Genre Classification Configuration

# Audio Processing Settings
SAMPLE_RATE = 22050  # Hz
AUDIO_DURATION = 30.0  # seconds
N_MFCC = 13  # Number of MFCC features

# Model Training Settings
TEST_SIZE = 0.2  # Proportion for test set
RANDOM_STATE = 42  # For reproducible results
CROSS_VALIDATION_FOLDS = 5

# Neural Network Settings
NN_EPOCHS = 100
NN_BATCH_SIZE = 32
NN_LEARNING_RATE = 0.001
NN_DROPOUT_RATE = 0.3

# Data Paths
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
MODELS_DIR = "models"
FEATURES_FILE = "data/processed/features.csv"

# Supported Audio Formats
SUPPORTED_FORMATS = [".wav", ".mp3", ".flac", ".m4a"]

# Default Genres (modify as needed)
DEFAULT_GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock"
]

# Feature Extraction Settings
EXTRACT_MFCC = True
EXTRACT_SPECTRAL = True
EXTRACT_TEMPO = True
EXTRACT_CHROMA = True

# Model Selection
MODELS_TO_TRAIN = [
    "random_forest",
    "svm",
    "knn", 
    "naive_bayes",
    "neural_network"
]

# Hyperparameter Grids for Grid Search
HYPERPARAMETERS = {
    "random_forest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10]
    },
    "svm": {
        "C": [0.1, 1, 10],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"]
    },
    "knn": {
        "n_neighbors": [3, 5, 7, 9],
        "weights": ["uniform", "distance"]
    }
}
