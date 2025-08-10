# Music Genre Classification Project

A comprehensive machine learning project for classifying music genres using audio feature extraction and multiple ML algorithms.

## 🎵 Project Overview

This project implements an end-to-end machine learning pipeline for music genre classification. It extracts audio features from music files and trains multiple models to predict genres automatically.

### Key Features
- **Audio Feature Extraction**: MFCCs, spectral features, tempo, chroma
- **Multiple ML Models**: Random Forest, SVM, KNN, Naive Bayes, Neural Networks
- **Comprehensive Evaluation**: Confusion matrices, classification reports, feature importance
- **Easy-to-Use Interface**: Command-line interface and Jupyter notebooks
- **Extensible Design**: Modular code for easy customization

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd PROJECT

# Install required packages
pip install -r requirements.txt
```

### 2. Dataset Setup

**Option A: Use Sample Data (for testing)**
```bash
python main.py --setup
```

**Option B: Add Your Own Music**
1. Create genre folders in `data/raw/`:
   ```
   data/raw/
   ├── blues/
   ├── classical/
   ├── jazz/
   ├── rock/
   └── pop/
   ```
2. Add audio files (.wav or .mp3) to respective genre folders

**Option C: Download GTZAN Dataset**
1. Visit: http://marsyas.info/downloads/datasets.html
2. Download "GTZAN Genre Collection"
3. Extract to `data/raw/`

### 3. Run the Complete Pipeline

```bash
# Extract features and train models
python main.py --full-pipeline
```

### 4. Make Predictions

```bash
# Predict genre of a single file
python main.py --predict "path/to/your/audio/file.wav"
```

## 📁 Project Structure

```
PROJECT/
├── data/
│   ├── raw/              # Raw audio files organized by genre
│   └── processed/        # Extracted features and processed data
├── src/
│   ├── feature_extraction.py    # Audio feature extraction
│   ├── model_training.py        # ML model training and evaluation
│   └── data_loader.py           # Dataset management utilities
├── models/               # Trained model files
├── notebooks/           # Jupyter notebooks for exploration
├── utils/               # Helper functions and utilities
├── config/              # Configuration files
├── main.py             # Main application entry point
└── requirements.txt    # Python dependencies
```

## 🔧 Usage

### Command Line Interface

```bash
# Setup dataset structure
python main.py --setup

# Extract features from audio files
python main.py --extract-features

# Train models
python main.py --train

# Evaluate trained models
python main.py --evaluate

# Run complete pipeline
python main.py --full-pipeline

# Predict single file
python main.py --predict "audio_file.wav" --model "random_forest"
```

### Jupyter Notebook

Open and run `notebooks/music_genre_classification.ipynb` for an interactive experience with detailed explanations and visualizations.

### Python API

```python
from src.feature_extraction import AudioFeatureExtractor
from src.model_training import MusicGenreClassifier

# Extract features
extractor = AudioFeatureExtractor()
features = extractor.extract_all_features("audio_file.wav")

# Train models
classifier = MusicGenreClassifier()
df, X, y = classifier.load_data("data/processed/features.csv")
results = classifier.train_models(X, y)

# Make predictions
prediction = classifier.predict_genre("new_audio_file.wav")
```

## 🎼 Audio Features

The system extracts the following features from audio files:

### MFCCs (Mel-frequency Cepstral Coefficients)
- 13 MFCC coefficients
- Captures timbral characteristics

### Spectral Features
- **Spectral Centroid**: Brightness of the sound
- **Spectral Bandwidth**: Width of the spectrum
- **Spectral Rolloff**: Frequency below which 85% of energy is contained
- **Zero Crossing Rate**: Rate of sign changes in the signal

### Temporal Features
- **Tempo**: Beats per minute (BPM)

### Harmonic Features
- **Chroma Features**: 12-dimensional pitch class profiles

## 🤖 Machine Learning Models

### Traditional Models
1. **Random Forest**: Ensemble of decision trees
2. **Support Vector Machine (SVM)**: With RBF kernel
3. **K-Nearest Neighbors (KNN)**: Distance-based classification
4. **Naive Bayes**: Probabilistic classifier

### Deep Learning
5. **Neural Network**: Multi-layer perceptron with dropout and batch normalization

## 📊 Model Evaluation

The system provides comprehensive evaluation metrics:

- **Accuracy**: Overall classification accuracy
- **Precision, Recall, F1-Score**: Per-genre and macro-averaged
- **Confusion Matrix**: Visual representation of predictions
- **Feature Importance**: For tree-based models
- **Cross-Validation**: Robust performance estimation

## 🎯 Supported Genres

Default genres (customizable):
- Blues
- Classical
- Country
- Disco
- Hip-hop
- Jazz
- Metal
- Pop
- Reggae
- Rock

## 📋 Requirements

### Python Dependencies
- numpy >= 1.21.0
- pandas >= 1.3.0
- scikit-learn >= 1.0.0
- tensorflow >= 2.8.0
- librosa >= 0.9.0
- matplotlib >= 3.5.0
- seaborn >= 0.11.0
- jupyter >= 1.0.0

### Audio Requirements
- **Formats**: WAV, MP3, FLAC, M4A
- **Recommended**: 22050 Hz sample rate, 30-second clips
- **Minimum**: At least 5 files per genre for meaningful training

## 🔄 Workflow

1. **Data Collection**: Organize music files by genre
2. **Feature Extraction**: Extract audio features using librosa
3. **Data Preprocessing**: Scale features and encode labels
4. **Model Training**: Train multiple ML models
5. **Evaluation**: Compare model performance
6. **Prediction**: Classify new music files

## 🛠️ Customization

### Adding New Genres
1. Create new folder in `data/raw/[new_genre]/`
2. Add audio files
3. Re-run feature extraction and training

### Custom Features
Modify `src/feature_extraction.py` to add new audio features:
```python
def extract_custom_feature(self, audio, sr):
    # Your custom feature extraction code
    return feature_value
```

### Model Hyperparameters
Edit `config/config.py` to adjust model parameters:
```python
HYPERPARAMETERS = {
    "random_forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 20, None]
    }
}
```

## 📈 Performance Tips

### For Better Results
1. **Balanced Dataset**: Ensure similar number of files per genre
2. **Quality Audio**: Use high-quality audio files
3. **Consistent Duration**: Trim/pad files to consistent length
4. **Data Augmentation**: Apply pitch shifting, time stretching
5. **Feature Engineering**: Experiment with additional features

### Troubleshooting
- **Low Accuracy**: Check dataset balance and quality
- **Overfitting**: Reduce model complexity or add more data
- **Memory Issues**: Process files in batches
- **Audio Errors**: Ensure proper audio formats and codecs

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- **GTZAN Dataset**: George Tzanetakis for the original music genre dataset
- **Librosa**: For audio analysis tools
- **Scikit-learn**: For machine learning algorithms
- **TensorFlow**: For deep learning capabilities

## 📞 Support

For questions, issues, or suggestions:
1. Check the [FAQ section](#faq)
2. Open an issue on GitHub
3. Review the Jupyter notebook for detailed examples

## 🔮 Future Enhancements

- [ ] Real-time audio classification
- [ ] Web interface for easy interaction
- [ ] Support for more audio formats
- [ ] Advanced deep learning architectures (CNN, RNN)
- [ ] Audio data augmentation techniques
- [ ] Distributed training for large datasets

---

**Happy Music Classification! 🎵🤖**
