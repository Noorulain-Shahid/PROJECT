"""
Audio Feature Extraction Module for Music Genre Classification

This module provides functions to extract various audio features from music files
using librosa library. Features include MFCCs, spectral features, tempo, and chroma.
"""

import librosa
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import soundfile as sf
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioFeatureExtractor:
    """Extract audio features from music files for genre classification."""
    
    def __init__(self, sample_rate: int = 22050, duration: Optional[float] = None):
        """
        Initialize the feature extractor.
        
        Args:
            sample_rate: Target sample rate for audio processing
            duration: Duration in seconds to process (None for full file)
        """
        self.sample_rate = sample_rate
        self.duration = duration
        
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file and return audio data and sample rate.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)
            return audio, sr
        except Exception as e:
            logger.error(f"Error loading audio file {file_path}: {e}")
            raise
    
    def extract_mfcc(self, audio: np.ndarray, sr: int, n_mfcc: int = 13) -> np.ndarray:
        """
        Extract MFCC features from audio.
        
        Args:
            audio: Audio time series
            sr: Sample rate
            n_mfcc: Number of MFCCs to extract
            
        Returns:
            MFCC features (mean values)
        """
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        return np.mean(mfcc, axis=1)
    
    def extract_spectral_features(self, audio: np.ndarray, sr: int) -> Dict[str, float]:
        """
        Extract spectral features from audio.
        
        Args:
            audio: Audio time series
            sr: Sample rate
            
        Returns:
            Dictionary of spectral features
        """
        features = {}
        
        # Spectral centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        features['spectral_centroid_mean'] = np.mean(spectral_centroid)
        features['spectral_centroid_std'] = np.std(spectral_centroid)
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
        features['spectral_bandwidth_std'] = np.std(spectral_bandwidth)
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        
        return features
    
    def extract_tempo(self, audio: np.ndarray, sr: int) -> float:
        """
        Extract tempo from audio.
        
        Args:
            audio: Audio time series
            sr: Sample rate
            
        Returns:
            Tempo in BPM
        """
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
        return float(tempo)
    
    def extract_chroma(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Extract chroma features from audio.
        
        Args:
            audio: Audio time series
            sr: Sample rate
            
        Returns:
            Chroma features (mean values)
        """
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        return np.mean(chroma, axis=1)
    
    def extract_all_features(self, file_path: str) -> Dict[str, float]:
        """
        Extract all features from an audio file.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            Dictionary containing all extracted features
        """
        try:
            # Load audio
            audio, sr = self.load_audio(file_path)
            
            features = {}
            
            # Extract MFCCs
            mfcc_features = self.extract_mfcc(audio, sr)
            for i, mfcc_val in enumerate(mfcc_features):
                features[f'mfcc_{i+1}'] = mfcc_val
            
            # Extract spectral features
            spectral_features = self.extract_spectral_features(audio, sr)
            features.update(spectral_features)
            
            # Extract tempo
            features['tempo'] = self.extract_tempo(audio, sr)
            
            # Extract chroma features
            chroma_features = self.extract_chroma(audio, sr)
            for i, chroma_val in enumerate(chroma_features):
                features[f'chroma_{i+1}'] = chroma_val
            
            # Add file metadata
            features['file_path'] = file_path
            features['duration'] = len(audio) / sr
            
            logger.info(f"Successfully extracted features from {file_path}")
            return features
            
        except Exception as e:
            logger.error(f"Error extracting features from {file_path}: {e}")
            raise


def extract_features_from_dataset(
    audio_dir: str, 
    output_file: str, 
    genres: List[str]
) -> pd.DataFrame:
    """
    Extract features from a dataset of audio files organized by genre.
    
    Args:
        audio_dir: Directory containing genre subdirectories with audio files
        output_file: Path to save the extracted features CSV
        genres: List of genre names
        
    Returns:
        DataFrame containing extracted features and labels
    """
    extractor = AudioFeatureExtractor()
    all_features = []
    
    audio_path = Path(audio_dir)
    
    for genre in genres:
        genre_path = audio_path / genre
        if not genre_path.exists():
            logger.warning(f"Genre directory {genre_path} not found")
            continue
            
        audio_files = list(genre_path.glob("*.wav")) + list(genre_path.glob("*.mp3"))
        
        for audio_file in audio_files:
            try:
                features = extractor.extract_all_features(str(audio_file))
                features['genre'] = genre
                all_features.append(features)
                
            except Exception as e:
                logger.error(f"Failed to process {audio_file}: {e}")
                continue
    
    # Create DataFrame
    df = pd.DataFrame(all_features)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    logger.info(f"Features saved to {output_file}")
    
    return df


if __name__ == "__main__":
    # Example usage
    extractor = AudioFeatureExtractor()
    
    # Example: Extract features from a single file
    # features = extractor.extract_all_features("path/to/audio/file.wav")
    # print("Extracted features:", features)
    
    print("Audio feature extraction module ready!")
    print("To use this module:")
    print("1. Place your audio files in data/raw/[genre_name]/ directories")
    print("2. Use extract_features_from_dataset() to process all files")
    print("3. Features will be saved as CSV for model training")
