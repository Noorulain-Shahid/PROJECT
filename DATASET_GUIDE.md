# Dataset Setup Guide for Music Genre Classification

## 📁 Dataset Structure

Your audio files should be organized in the following structure:

```
data/raw/
├── blues/
│   ├── blues_song_001.wav
│   ├── blues_song_002.wav
│   └── ...
├── classical/
│   ├── classical_piece_001.wav
│   ├── classical_piece_002.wav
│   └── ...
├── jazz/
│   ├── jazz_track_001.wav
│   ├── jazz_track_002.wav
│   └── ...
└── [other_genres]/
    ├── song_001.wav
    └── ...
```

## 🎵 Recommended Datasets

### 1. GTZAN Genre Collection (Most Popular)
- **Size**: 1,000 tracks (100 per genre)
- **Genres**: 10 genres (blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock)
- **Duration**: 30 seconds per track
- **Format**: WAV files
- **Download**: http://marsyas.info/downloads/datasets.html
- **Setup**: Extract and copy genre folders to `data/raw/`

### 2. Free Music Archive (FMA)
- **Repository**: https://github.com/mdeff/fma
- **Variants**: 
  - FMA Small: 8,000 tracks, 8 genres
  - FMA Medium: 25,000 tracks, 16 genres
  - FMA Large: 106,574 tracks, 161 genres
- **Format**: MP3 files
- **Setup**: Download metadata and organize by genre

### 3. Million Song Dataset
- **Size**: 1+ million songs
- **Format**: Audio features (not raw audio)
- **Use**: For advanced feature-based approaches
- **Website**: http://millionsongdataset.com/

### 4. Your Own Music Collection
- **Requirements**: Organized by genre
- **Formats**: WAV, MP3, FLAC, M4A
- **Recommendation**: At least 20-50 songs per genre

## ⚙️ Audio Specifications

### Recommended Settings
- **Sample Rate**: 22050 Hz or 44100 Hz
- **Duration**: 30 seconds (for consistency)
- **Channels**: Mono or Stereo (converted to mono during processing)
- **Bit Depth**: 16-bit or higher

### File Formats
- ✅ **WAV**: Uncompressed, best quality
- ✅ **MP3**: Compressed, widely supported
- ✅ **FLAC**: Lossless compression
- ✅ **M4A/AAC**: Apple format, good quality

## 🔧 Data Preparation Tips

### 1. Audio Quality
- Use high-quality audio files
- Avoid heavily compressed files
- Ensure consistent volume levels

### 2. Genre Selection
- Start with 5-10 distinct genres
- Ensure clear genre boundaries
- Consider sub-genres carefully

### 3. Dataset Balance
- Aim for equal numbers of tracks per genre
- Minimum: 20 tracks per genre
- Recommended: 50+ tracks per genre
- Optimal: 100+ tracks per genre

### 4. Track Selection
- Choose representative tracks for each genre
- Include variety within each genre
- Avoid duplicate or very similar tracks

## 🚀 Quick Setup Options

### Option 1: GTZAN (Recommended for Beginners)
```bash
# 1. Download GTZAN from http://marsyas.info/downloads/datasets.html
# 2. Extract the zip file
# 3. Copy genre folders to data/raw/
# 4. Run feature extraction
python main.py --extract-features
```

### Option 2: Use Your Music Collection
```bash
# 1. Create genre folders in data/raw/
mkdir data/raw/rock data/raw/pop data/raw/jazz

# 2. Copy your music files to appropriate folders
# 3. Run the setup
python main.py --setup
```

### Option 3: Sample Dataset (for Testing)
```bash
# Creates sample structure and dummy data
python main.py --setup
```

## 📊 Dataset Validation

After organizing your dataset, validate it:

```python
from src.data_loader import DatasetManager

manager = DatasetManager("data")
genre_counts = manager.validate_dataset_structure()
stats = manager.get_dataset_statistics()
```

### Validation Checklist
- [ ] Files are in correct genre folders
- [ ] Audio files are in supported formats
- [ ] Each genre has sufficient samples
- [ ] File sizes are reasonable
- [ ] No corrupted audio files

## 🛠️ Data Augmentation (Advanced)

To increase dataset size and improve model robustness:

### Techniques
1. **Pitch Shifting**: Change pitch without affecting tempo
2. **Time Stretching**: Change tempo without affecting pitch
3. **Noise Addition**: Add background noise
4. **Dynamic Range Compression**: Modify volume dynamics
5. **Reverb/Echo**: Add acoustic effects

### Implementation
```python
import librosa
import numpy as np

def augment_audio(y, sr):
    # Pitch shifting
    y_pitch = librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
    
    # Time stretching
    y_stretch = librosa.effects.time_stretch(y, rate=1.2)
    
    # Add noise
    noise = np.random.normal(0, 0.01, len(y))
    y_noise = y + noise
    
    return [y_pitch, y_stretch, y_noise]
```

## 🔍 Common Issues and Solutions

### Issue: Insufficient Data
**Solution**: 
- Use data augmentation
- Combine similar genres
- Download additional datasets

### Issue: Imbalanced Dataset
**Solution**:
- Use stratified sampling
- Apply class weights in models
- Generate synthetic samples

### Issue: Audio Format Errors
**Solution**:
- Convert files to WAV format
- Check file integrity
- Update audio codecs

### Issue: Poor Genre Separation
**Solution**:
- Review genre definitions
- Use more distinct genres
- Increase feature diversity

## 📈 Expected Performance

### Dataset Size vs. Accuracy
- **Small** (10-20 per genre): 60-70% accuracy
- **Medium** (50-100 per genre): 70-80% accuracy  
- **Large** (100+ per genre): 80-90% accuracy

### Genre Difficulty
- **Easy**: Classical vs. Rock vs. Jazz
- **Medium**: Pop vs. Rock vs. Country
- **Hard**: Sub-genres (Progressive Rock vs. Classic Rock)

## 🎯 Next Steps

1. **Organize your dataset** using one of the options above
2. **Validate your data** using the validation tools
3. **Extract features** with `python main.py --extract-features`
4. **Train models** with `python main.py --train`
5. **Evaluate results** and iterate on your dataset

Good luck with your music genre classification project! 🎵🤖
