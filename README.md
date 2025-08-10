# Music Genre Classification Project

A simple machine learning project for classifying music genres using audio feature extraction.

## 📝 Project Overview

This project implements an easy-to-understand machine learning pipeline for music genre classification. It extracts audio features from music files and trains multiple models to predict music genres automatically.

### Key Features
- **Audio Feature Extraction**: Extracts meaningful features from music using librosa
- **Multiple ML Models**: Trains several models (Random Forest, SVM, KNN, Naive Bayes)
- **Easy Evaluation**: Shows accuracy scores and confusion matrices 
- **Simple Interface**: Command-line interface and Jupyter notebook
- **Beginner Friendly**: Clear code with helpful comments

## 🚀 Quick Start

### 1. Installation

```bash
# Install required packages
pip install -r requirements.txt
```

### 2. Dataset Setup

```bash
# Create folder structure
python main.py --setup

# Add your music files to the genre folders in data/raw/
# For example:
#   - data/raw/rock/song1.mp3, song2.mp3, ...
#   - data/raw/pop/song1.mp3, song2.mp3, ...
#   - data/raw/jazz/song1.mp3, song2.mp3, ...
```

### 3. Run the Pipeline

```bash
# Extract features from your music files
python main.py --extract-features

# Train classification models
python main.py --train

# OR run the complete pipeline at once
python main.py --full-pipeline
```

### 4. Make Predictions

```bash
# Predict the genre of a music file
python main.py --predict "path/to/music/file.mp3"
```

## 📁 Project Structure

```
PROJECT/
├── data/
│   ├── raw/              # Your music files organized by genre
│   └── processed/        # Extracted features (CSV file)
├── src/
│   ├── feature_extraction.py  # Audio feature extraction code
│   ├── model_training.py      # ML model training code
│   └── data_loader.py         # Dataset management code
├── models/               # Saved trained models
├── notebooks/           # Jupyter notebook for visualization
├── main.py              # Main program
└── requirements.txt     # Required packages
```

## 🔧 Usage

### Command-Line Interface

```bash
# Create the dataset structure
python main.py --setup

# Extract features from your music files
python main.py --extract-features

# Train machine learning models
python main.py --train

# Evaluate how well the models perform
python main.py --evaluate

# Run the complete pipeline at once
python main.py --full-pipeline

# Predict the genre of a new music file
python main.py --predict "your_song.mp3" --model "random_forest"
```

### Jupyter Notebook

For a visual experience with graphs and explanations:

```bash
# Launch the Jupyter notebook
jupyter notebook notebooks/music_genre_classification.ipynb
```

### How It Works

1. **Feature Extraction**: Converts audio into numerical features (MFCCs, spectral features)
2. **Model Training**: Trains several machine learning models on these features
3. **Evaluation**: Tests how well the models can identify music genres
4. **Prediction**: Uses the trained models to classify new music

## � Audio Features

The program extracts these features from your music files:

- **MFCCs**: Represents the timbre and texture of the sound
- **Spectral Centroid**: Measures the "brightness" of the sound
- **Zero Crossing Rate**: Indicates the noisiness of the audio
- **Tempo**: The speed of the music (beats per minute)
- **Chroma Features**: Represents the musical notes present

## 🤖 Machine Learning Models

The program uses these models:

1. **Random Forest**: Good all-around classifier that works well for audio
2. **Support Vector Machine (SVM)**: Effective for complex feature spaces
3. **K-Nearest Neighbors (KNN)**: Simple classifier based on similar examples
4. **Naive Bayes**: Fast probabilistic classifier

## 📊 Model Evaluation

The evaluation shows:

- **Accuracy Scores**: How often the models predict correctly
- **Confusion Matrix**: Shows which genres get confused with each other
- **Classification Report**: Detailed metrics for each genre

## 🎯 Supported Genres

You can use any genres you want! Some common ones are:
- Rock
- Pop
- Jazz
- Classical
- Hip-hop
- Metal
- Blues
- Country
- Reggae
- Disco

## 📋 Requirements

### Python Packages
- numpy
- pandas
- scikit-learn
- librosa (for audio processing)
- matplotlib (for visualization)
- seaborn (for visualization)
- jupyter (for notebooks)

### Audio Files
- **Formats**: WAV and MP3 work best
- **Recommendation**: 20-30 second clips per song
- **Dataset Size**: At least 10 files per genre for good results

## � Simple Workflow

1. **Organize music files** into genre folders
2. **Extract features** from the audio
3. **Train models** on these features
4. **Evaluate** how well the models perform
5. **Predict** genres for new songs

## ✨ Tips for Success

### Improving Your Results
1. **More Music**: Add more songs to each genre (30+ per genre is ideal)
2. **Balanced Dataset**: Try to have similar numbers of songs in each genre
3. **Quality Audio**: Higher quality audio files work better
4. **Consistent Length**: Try to use songs of similar length

### Common Issues
- **Low Accuracy**: This usually means you need more training data
- **Slow Processing**: Try using shorter audio clips
- **Model Confusion**: Some genres (like rock and metal) are naturally similar

## � Project for Beginners

This project is designed to be easy to understand for beginners in machine learning. It demonstrates:

1. **Feature Extraction**: Converting audio to numbers
2. **Classification**: Training models to recognize patterns
3. **Evaluation**: Testing how well models perform
4. **Practical ML**: Applying machine learning to a real-world problem

## 🎓 Learning Outcomes

By working with this project, you'll learn:

- How to process audio data for machine learning
- How different ML algorithms work on the same data
- How to evaluate and compare model performance
- How to use a trained model to make predictions

## 🔮 Possible Enhancements

If you want to expand the project:

- Add more genres or subgenres
- Try different audio features
- Create a simple web interface to upload songs
- Experiment with deep learning models

---

**Enjoy classifying music! 🎵🎧**
