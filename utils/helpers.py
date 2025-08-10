"""
Utility Functions for Music Genre Classification Project

This module contains helper functions for data processing, visualization,
and model evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path
from typing import List, Dict, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_directory_structure(base_dir: str) -> None:
    """
    Create the required directory structure for the project.
    
    Args:
        base_dir: Base directory for the project
    """
    directories = [
        "data/raw",
        "data/processed", 
        "models",
        "notebooks",
        "src",
        "utils",
        "config"
    ]
    
    for directory in directories:
        dir_path = Path(base_dir) / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {dir_path}")


def plot_feature_distributions(df: pd.DataFrame, features: List[str], 
                             genre_col: str = 'genre', figsize: Tuple[int, int] = (15, 10)) -> None:
    """
    Plot feature distributions by genre.
    
    Args:
        df: DataFrame containing features and genres
        features: List of feature names to plot
        genre_col: Name of the genre column
        figsize: Figure size
    """
    n_features = len(features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.ravel() if n_rows > 1 else [axes] if n_cols == 1 else axes
    
    for i, feature in enumerate(features):
        if i < len(axes):
            sns.boxplot(data=df, x=genre_col, y=feature, ax=axes[i])
            axes[i].set_title(f'{feature} by Genre')
            axes[i].tick_params(axis='x', rotation=45)
    
    # Hide empty subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix_pretty(y_true, y_pred, class_names, title="Confusion Matrix"):
    """
    Plot a pretty confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of the classes
        title: Title for the plot
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.show()


def calculate_genre_statistics(df: pd.DataFrame, genre_col: str = 'genre') -> pd.DataFrame:
    """
    Calculate statistics for each genre.
    
    Args:
        df: DataFrame containing audio features
        genre_col: Name of the genre column
        
    Returns:
        DataFrame with genre statistics
    """
    stats = []
    
    for genre in df[genre_col].unique():
        genre_data = df[df[genre_col] == genre]
        
        # Calculate basic statistics
        stats.append({
            'genre': genre,
            'count': len(genre_data),
            'avg_tempo': genre_data['tempo'].mean() if 'tempo' in genre_data.columns else None,
            'avg_spectral_centroid': genre_data['spectral_centroid_mean'].mean() if 'spectral_centroid_mean' in genre_data.columns else None,
            'avg_zcr': genre_data['zcr_mean'].mean() if 'zcr_mean' in genre_data.columns else None,
            'avg_duration': genre_data['duration'].mean() if 'duration' in genre_data.columns else None
        })
    
    return pd.DataFrame(stats)


def validate_audio_file(file_path: str) -> bool:
    """
    Validate if a file is a supported audio format.
    
    Args:
        file_path: Path to the audio file
        
    Returns:
        True if file is valid, False otherwise
    """
    supported_extensions = ['.wav', '.mp3', '.flac', '.m4a', '.aac']
    file_ext = Path(file_path).suffix.lower()
    return file_ext in supported_extensions


def get_audio_files_in_directory(directory: str) -> List[str]:
    """
    Get all audio files in a directory.
    
    Args:
        directory: Directory to search
        
    Returns:
        List of audio file paths
    """
    audio_files = []
    directory_path = Path(directory)
    
    if not directory_path.exists():
        logger.warning(f"Directory does not exist: {directory}")
        return audio_files
    
    for file_path in directory_path.rglob("*"):
        if file_path.is_file() and validate_audio_file(str(file_path)):
            audio_files.append(str(file_path))
    
    return sorted(audio_files)


def split_dataset_by_genre(df: pd.DataFrame, test_ratio: float = 0.2, 
                          random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataset maintaining genre proportions.
    
    Args:
        df: DataFrame containing features and genres
        test_ratio: Proportion for test set
        random_state: Random seed
        
    Returns:
        Tuple of (train_df, test_df)
    """
    from sklearn.model_selection import train_test_split
    
    train_dfs = []
    test_dfs = []
    
    for genre in df['genre'].unique():
        genre_data = df[df['genre'] == genre]
        
        if len(genre_data) < 2:
            # If only one sample, put in training set
            train_dfs.append(genre_data)
            continue
        
        train_genre, test_genre = train_test_split(
            genre_data, test_size=test_ratio, random_state=random_state
        )
        
        train_dfs.append(train_genre)
        test_dfs.append(test_genre)
    
    train_df = pd.concat(train_dfs, ignore_index=True)
    test_df = pd.concat(test_dfs, ignore_index=True) if test_dfs else pd.DataFrame()
    
    return train_df, test_df


def print_dataset_summary(df: pd.DataFrame, title: str = "Dataset Summary") -> None:
    """
    Print a comprehensive summary of the dataset.
    
    Args:
        df: DataFrame containing the dataset
        title: Title for the summary
    """
    print(f"\n{title}")
    print("=" * len(title))
    print(f"Total samples: {len(df)}")
    print(f"Number of features: {df.select_dtypes(include=[np.number]).shape[1] - 1}")  # -1 for genre
    print(f"Number of genres: {df['genre'].nunique()}")
    print(f"Genres: {', '.join(df['genre'].unique())}")
    
    print(f"\nGenre distribution:")
    genre_counts = df['genre'].value_counts()
    for genre, count in genre_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {genre}: {count} ({percentage:.1f}%)")
    
    print(f"\nDataset balance:")
    min_count = genre_counts.min()
    max_count = genre_counts.max()
    balance_ratio = min_count / max_count
    print(f"  Min samples per genre: {min_count}")
    print(f"  Max samples per genre: {max_count}")
    print(f"  Balance ratio: {balance_ratio:.2f}")
    
    if balance_ratio < 0.5:
        print("  ⚠️  Dataset is imbalanced. Consider data augmentation or stratified sampling.")
    else:
        print("  ✅ Dataset is reasonably balanced.")


def save_model_predictions(y_true, y_pred, model_name: str, 
                          class_names: List[str], output_dir: str) -> None:
    """
    Save model predictions and metrics to files.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        model_name: Name of the model
        class_names: Names of the classes
        output_dir: Directory to save results
    """
    from sklearn.metrics import classification_report, confusion_matrix
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'true_label': y_true,
        'predicted_label': y_pred,
        'correct': y_true == y_pred
    })
    predictions_df.to_csv(output_path / f"{model_name}_predictions.csv", index=False)
    
    # Save classification report
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(output_path / f"{model_name}_classification_report.csv")
    
    # Save confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(output_path / f"{model_name}_confusion_matrix.csv")
    
    logger.info(f"Model results saved to {output_path}")


def create_genre_mapping_template(output_file: str) -> None:
    """
    Create a template file for genre mapping.
    
    Args:
        output_file: Path to save the template
    """
    template_content = """# Genre Mapping Template
# This file helps organize your music collection by mapping filename patterns to genres
# Edit the patterns below to match your file naming conventions

# Format: "filename_pattern": "genre_name"
genre_mapping = {
    # Blues patterns
    "blues": "blues",
    "bb_king": "blues",
    "muddy_waters": "blues",
    
    # Classical patterns  
    "classical": "classical",
    "bach": "classical",
    "mozart": "classical",
    "beethoven": "classical",
    
    # Jazz patterns
    "jazz": "jazz", 
    "miles_davis": "jazz",
    "john_coltrane": "jazz",
    
    # Rock patterns
    "rock": "rock",
    "led_zeppelin": "rock",
    "queen": "rock",
    
    # Pop patterns
    "pop": "pop",
    "taylor_swift": "pop",
    "ed_sheeran": "pop",
    
    # Hip-hop patterns
    "hiphop": "hiphop",
    "hip_hop": "hiphop",
    "rap": "hiphop",
    "eminem": "hiphop",
    
    # Add more patterns as needed...
}

# Instructions:
# 1. Modify the patterns above to match your music files
# 2. Add new patterns for any additional genres
# 3. Run the organize_custom_dataset() function with this mapping
"""
    
    with open(output_file, 'w') as f:
        f.write(template_content)
    
    logger.info(f"Genre mapping template created: {output_file}")


if __name__ == "__main__":
    print("Music Genre Classification Utilities")
    print("Available functions:")
    print("- create_directory_structure()")
    print("- plot_feature_distributions()")
    print("- plot_confusion_matrix_pretty()")
    print("- calculate_genre_statistics()")
    print("- validate_audio_file()")
    print("- get_audio_files_in_directory()")
    print("- split_dataset_by_genre()")
    print("- print_dataset_summary()")
    print("- save_model_predictions()")
    print("- create_genre_mapping_template()")
