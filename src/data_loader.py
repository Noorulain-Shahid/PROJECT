"""
Data Loading and Dataset Management Utilities

This module provides utilities for downloading, organizing, and loading
music datasets for genre classification.
"""

import os
import requests
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import List, Dict, Optional
import shutil

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetManager:
    """Manage music genre datasets for classification."""
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the dataset manager.
        
        Args:
            data_dir: Base directory for data storage
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Create directories if they don't exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def create_sample_dataset_structure(self) -> None:
        """
        Create a sample dataset structure with genre folders.
        This helps users understand how to organize their data.
        """
        genres = [
            'blues', 'classical', 'country', 'disco', 'hiphop',
            'jazz', 'metal', 'pop', 'reggae', 'rock'
        ]
        
        for genre in genres:
            genre_dir = self.raw_dir / genre
            genre_dir.mkdir(exist_ok=True)
            
            # Create a README file in each genre directory
            readme_content = f"""# {genre.title()} Music Files

Place your {genre} music files (.wav or .mp3) in this directory.

File naming convention:
- Use descriptive names
- Avoid special characters
- Example: {genre}_song_01.wav, {genre}_track_001.mp3

Recommended audio specifications:
- Format: WAV or MP3
- Sample rate: 22050 Hz or 44100 Hz
- Duration: 30 seconds (for consistent processing)
- Mono or stereo (will be converted to mono during processing)
"""
            
            with open(genre_dir / "README.md", "w") as f:
                f.write(readme_content)
        
        logger.info(f"Created sample dataset structure in {self.raw_dir}")
        logger.info(f"Genres: {', '.join(genres)}")
    
    def download_gtzan_dataset(self) -> bool:
        """
        Download the GTZAN Genre Collection dataset.
        Note: This is a placeholder function. Users need to manually download
        the dataset due to licensing restrictions.
        
        Returns:
            Success status
        """
        logger.info("GTZAN Dataset Download Instructions:")
        logger.info("=" * 50)
        logger.info("Due to licensing restrictions, please manually download the GTZAN dataset:")
        logger.info("1. Visit: http://marsyas.info/downloads/datasets.html")
        logger.info("2. Download: 'GTZAN Genre Collection'")
        logger.info("3. Extract the zip file")
        logger.info("4. Copy genre folders to: " + str(self.raw_dir))
        logger.info("")
        logger.info("Alternative datasets you can use:")
        logger.info("- Free Music Archive (FMA): https://github.com/mdeff/fma")
        logger.info("- Million Song Dataset: http://millionsongdataset.com/")
        logger.info("- Your own music collection organized by genre")
        
        return False
    
    def validate_dataset_structure(self) -> Dict[str, int]:
        """
        Validate the dataset structure and count files per genre.
        
        Returns:
            Dictionary with genre names and file counts
        """
        genre_counts = {}
        
        for genre_dir in self.raw_dir.iterdir():
            if genre_dir.is_dir() and not genre_dir.name.startswith('.'):
                audio_files = list(genre_dir.glob("*.wav")) + list(genre_dir.glob("*.mp3"))
                genre_counts[genre_dir.name] = len(audio_files)
        
        logger.info("Dataset validation results:")
        total_files = 0
        for genre, count in genre_counts.items():
            logger.info(f"  {genre}: {count} files")
            total_files += count
        
        logger.info(f"Total audio files: {total_files}")
        
        if total_files == 0:
            logger.warning("No audio files found! Please add music files to genre directories.")
        
        return genre_counts
    
    def create_sample_audio_info(self) -> None:
        """
        Create sample audio file information for demonstration.
        This creates CSV files with metadata about sample audio files.
        """
        # Create sample metadata for demonstration
        sample_data = []
        genres = ['blues', 'classical', 'country', 'disco', 'hiphop',
                 'jazz', 'metal', 'pop', 'reggae', 'rock']
        
        for genre in genres:
            for i in range(5):  # 5 sample files per genre
                sample_data.append({
                    'filename': f'{genre}_sample_{i+1:03d}.wav',
                    'genre': genre,
                    'duration': np.random.uniform(20, 40),  # Random duration 20-40 seconds
                    'sample_rate': 22050,
                    'channels': 1,
                    'file_path': str(self.raw_dir / genre / f'{genre}_sample_{i+1:03d}.wav')
                })
        
        # Save sample metadata
        df = pd.DataFrame(sample_data)
        metadata_file = self.processed_dir / "sample_metadata.csv"
        df.to_csv(metadata_file, index=False)
        
        logger.info(f"Created sample metadata file: {metadata_file}")
        logger.info(f"Sample dataset contains {len(sample_data)} files across {len(genres)} genres")
    
    def organize_custom_dataset(self, source_dir: str, genre_mapping: Dict[str, str]) -> None:
        """
        Organize a custom dataset based on a genre mapping.
        
        Args:
            source_dir: Directory containing audio files
            genre_mapping: Dictionary mapping filename patterns to genres
        """
        source_path = Path(source_dir)
        
        if not source_path.exists():
            logger.error(f"Source directory {source_dir} does not exist")
            return
        
        moved_files = 0
        
        for audio_file in source_path.glob("*"):
            if audio_file.suffix.lower() in ['.wav', '.mp3', '.flac', '.m4a']:
                # Determine genre based on filename
                genre = None
                for pattern, mapped_genre in genre_mapping.items():
                    if pattern.lower() in audio_file.name.lower():
                        genre = mapped_genre
                        break
                
                if genre:
                    # Create genre directory if it doesn't exist
                    genre_dir = self.raw_dir / genre
                    genre_dir.mkdir(exist_ok=True)
                    
                    # Copy file to genre directory
                    destination = genre_dir / audio_file.name
                    shutil.copy2(audio_file, destination)
                    moved_files += 1
                    
                    logger.info(f"Moved {audio_file.name} to {genre} directory")
                else:
                    logger.warning(f"Could not determine genre for {audio_file.name}")
        
        logger.info(f"Organized {moved_files} files into genre directories")
    
    def get_dataset_statistics(self) -> pd.DataFrame:
        """
        Get comprehensive statistics about the dataset.
        
        Returns:
            DataFrame with dataset statistics
        """
        stats = []
        
        for genre_dir in self.raw_dir.iterdir():
            if genre_dir.is_dir() and not genre_dir.name.startswith('.'):
                audio_files = list(genre_dir.glob("*.wav")) + list(genre_dir.glob("*.mp3"))
                
                stats.append({
                    'genre': genre_dir.name,
                    'num_files': len(audio_files),
                    'total_size_mb': sum(f.stat().st_size for f in audio_files) / (1024 * 1024),
                    'avg_file_size_mb': (sum(f.stat().st_size for f in audio_files) / len(audio_files) / (1024 * 1024)) if audio_files else 0
                })
        
        df = pd.DataFrame(stats)
        
        if not df.empty:
            logger.info("Dataset Statistics:")
            logger.info(df.to_string(index=False))
        
        return df
    
    def create_train_test_split(self, test_ratio: float = 0.2, random_state: int = 42) -> None:
        """
        Create train/test splits by moving files to separate directories.
        
        Args:
            test_ratio: Proportion of files to use for testing
            random_state: Random seed for reproducible splits
        """
        np.random.seed(random_state)
        
        train_dir = self.data_dir / "train"
        test_dir = self.data_dir / "test"
        
        train_dir.mkdir(exist_ok=True)
        test_dir.mkdir(exist_ok=True)
        
        for genre_dir in self.raw_dir.iterdir():
            if genre_dir.is_dir() and not genre_dir.name.startswith('.'):
                audio_files = list(genre_dir.glob("*.wav")) + list(genre_dir.glob("*.mp3"))
                
                if not audio_files:
                    continue
                
                # Shuffle files
                np.random.shuffle(audio_files)
                
                # Split files
                n_test = int(len(audio_files) * test_ratio)
                test_files = audio_files[:n_test]
                train_files = audio_files[n_test:]
                
                # Create genre directories in train/test
                (train_dir / genre_dir.name).mkdir(exist_ok=True)
                (test_dir / genre_dir.name).mkdir(exist_ok=True)
                
                # Copy files
                for file in train_files:
                    shutil.copy2(file, train_dir / genre_dir.name / file.name)
                
                for file in test_files:
                    shutil.copy2(file, test_dir / genre_dir.name / file.name)
                
                logger.info(f"{genre_dir.name}: {len(train_files)} train, {len(test_files)} test files")


def download_sample_audio(save_dir: str) -> None:
    """
    Download sample audio files for testing.
    This function provides instructions for obtaining sample data.
    
    Args:
        save_dir: Directory to save sample files
    """
    logger.info("Sample Audio Download Instructions:")
    logger.info("=" * 40)
    logger.info("To get started with sample audio files:")
    logger.info("")
    logger.info("1. Free Music Archive (FMA) - Small Dataset:")
    logger.info("   - Visit: https://github.com/mdeff/fma")
    logger.info("   - Download: fma_small.zip (7.2 GB)")
    logger.info("   - Contains 8,000 tracks across 8 genres")
    logger.info("")
    logger.info("2. Freesound.org:")
    logger.info("   - Search for Creative Commons music by genre")
    logger.info("   - Download individual tracks")
    logger.info("")
    logger.info("3. Create your own dataset:")
    logger.info("   - Use music from your personal collection")
    logger.info("   - Ensure you have rights to use the audio")
    logger.info("   - Organize by genre in separate folders")
    logger.info("")
    logger.info(f"Save files to: {save_dir}")


if __name__ == "__main__":
    # Example usage
    manager = DatasetManager()
    
    print("Music Genre Dataset Manager")
    print("=" * 30)
    
    # Create sample structure
    manager.create_sample_dataset_structure()
    
    # Create sample metadata
    manager.create_sample_audio_info()
    
    # Validate dataset
    manager.validate_dataset_structure()
    
    # Get statistics
    manager.get_dataset_statistics()
    
    print("\nNext steps:")
    print("1. Add your audio files to the genre directories in data/raw/")
    print("2. Run feature extraction: python src/feature_extraction.py")
    print("3. Train models: python src/model_training.py")
