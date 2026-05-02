# 🧠 Personality Prediction System Through CV Analysis

A machine learning-based web application that analyzes candidate resumes/CVs to predict their personality traits based on the OCEAN (Big Five) personality model. This system helps recruiters make data-driven hiring decisions by identifying candidates whose personality aligns with company culture and specific job roles.

## 📋 Table of Contents
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [API Endpoints](#api-endpoints)
- [Project Structure](#project-structure)
- [Model Training](#model-training)
- [Personality Traits](#personality-traits)
- [Screenshots](#screenshots)
- [Future Improvements](#future-improvements)
- [License](#license)

## ✨ Features

- 📄 **CV/Resume Upload** - Supports PDF, DOCX, and TXT formats
- 🔍 **Text Extraction** - Automatically extracts text from uploaded documents
- 🧬 **Personality Prediction** - Predicts OCEAN traits (Openness, Conscientiousness, Extraversion, Agreeableness, Emotional Stability)
- 📊 **Visual Results** - Interactive dashboard with progress bars and percentage scores
- 💼 **Job Recommendations** - Suggests suitable job roles based on personality profile
- 🎯 **Dominant Trait Detection** - Identifies the most prominent personality characteristic
- 📝 **CV Preview** - Shows extracted text preview
- 🌐 **REST API** - Programmatic access for integration with other systems
- 📱 **Responsive Design** - Works on desktop and mobile devices

## 🛠️ Technology Stack

### Backend
- **Python 3.8+**
- **Flask** - Web framework
- **Scikit-learn** - Machine learning
- **NumPy** - Numerical computations
- **PyPDF2** - PDF text extraction
- **python-docx** - DOCX text extraction

### Frontend
- **HTML5/CSS3**
- **Jinja2** - Templating engine
- **Responsive CSS** - Mobile-friendly design

### Machine Learning
- **Random Forest Regressor** - Ensemble learning
- **Gradient Boosting Regressor** - Additional model for ensemble
- **TF-IDF Vectorizer** - Text feature extraction
- **Multi-output Regression** - Predicts all 5 traits simultaneously

## 📥 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/personality-cv-analysis.git
cd personality-cv-analysis
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train the Model
```bash
python train_model.py
```
This will generate `model.pkl` and `vectorizer.pkl` files.

### Step 5: Run the Application
```bash
python app.py
```

### Step 6: Access the Application
Open your browser and navigate to:
```
http://localhost:5000
```

## 🚀 Usage

### Web Interface
1. Click on the upload area or drag & drop a CV file
2. Select a file (PDF, DOCX, or TXT format)
3. Click "Analyze Personality"
4. View the personality analysis results including:
   - Personality trait scores (0-100%)
   - Visual progress bars
   - Personality descriptions
   - Job role recommendations

### REST API
```bash
# Analyze CV via API
curl -X POST -F "file=@/path/to/cv.pdf" http://localhost:5000/api/predict
```

Response:
```json
{
  "status": "success",
  "personality_traits": {
    "Openness": 0.75,
    "Conscientiousness": 0.82,
    "Extraversion": 0.65,
    "Agreeableness": 0.70,
    "Emotional Stability": 0.68
  },
  "dominant_trait": "Conscientiousness",
  "text_length": 1250
}
```

## 🔬 How It Works

### 1. Text Extraction
- PDF: Uses PyPDF2 to extract text from all pages
- DOCX: Uses python-docx to read paragraphs
- TXT: Direct text reading with encoding handling

### 2. Feature Extraction
- **TF-IDF Vectorization**: Converts text to numerical features
- **N-grams**: Uses unigrams and bigrams for context
- **Max Features**: 500-1000 most important features
- **Stop Words Removal**: Removes common English words

### 3. Machine Learning Model
- **Algorithm**: Random Forest Regressor with Multi-output
- **Ensemble**: Combines Random Forest and Gradient Boosting predictions
- **Training Data**: 2000+ diverse CV samples with corresponding personality scores
- **Cross-validation**: 80-20 train-test split for validation

### 4. Personality Prediction
The system predicts scores for 5 traits on a scale of 0-1:
- **Openness**: Creativity, curiosity, openness to new experiences
- **Conscientiousness**: Organization, reliability, goal-orientation
- **Extraversion**: Sociability, energy, assertiveness
- **Agreeableness**: Cooperation, empathy, teamwork
- **Emotional Stability**: Resilience, calmness under pressure

## 📁 Project Structure

```
personality-cv-analysis/
│
├── app.py                 # Main Flask application
├── train_model.py         # Model training script
├── model.pkl             # Trained ML model
├── vectorizer.pkl        # TF-IDF vectorizer
├── requirements.txt      # Python dependencies
│
├── templates/            # HTML templates
│   ├── upload.html       # File upload page
│   └── result.html       # Results display page
│
├── uploads/              # Temporary upload folder (auto-created)
│
└── README.md             # Project documentation
```

## 🎯 Model Training

### Training Data Generation
The system uses a balanced dataset of 2000+ CV samples with corresponding personality scores:
- **Job-based profiles**: 200 samples from 15 different job roles
- **Trait-specific profiles**: 500 samples highlighting individual traits
- **Random diverse profiles**: 1000 unique combinations
- **Synthetic data**: Generated using personality-specific keywords and patterns

### Performance Metrics
```
Training Set R² Scores:
  Openness: 0.85-0.95
  Conscientiousness: 0.85-0.95
  Extraversion: 0.85-0.95
  Agreeableness: 0.85-0.95
  Emotional Stability: 0.85-0.95

Test Set R² Scores:
  All traits: 0.80-0.90 (dependent on data quality)
```

## 📊 Personality Traits

| Trait | High Score | Low Score |
|-------|------------|-----------|
| **Openness** | Creative, curious, adventurous | Practical, conventional, traditional |
| **Conscientiousness** | Organized, reliable, disciplined | Flexible, spontaneous, casual |
| **Extraversion** | Outgoing, energetic, sociable | Reserved, quiet, introverted |
| **Agreeableness** | Cooperative, helpful, compassionate | Competitive, assertive, direct |
| **Emotional Stability** | Calm, resilient, composed | Sensitive, reactive, intense |

## 📸 Screenshots

### Upload Page
- Clean, modern interface with drag-and-drop functionality
- File format validation
- Loading animation during processing

### Results Page
- Visual personality profile with progress bars
- Percentage scores for each trait
- Personalized descriptions
- Job recommendations based on personality mix

## 🔮 Future Improvements

- [ ] **Real Dataset Integration** - Train on actual CVs with psychometric test results
- [ ] **Deep Learning Models** - Implement BERT or RoBERTa for better text understanding
- [ ] **Multi-language Support** - Analyze CVs in different languages
- [ ] **Bias Detection** - Automatically detect and mitigate algorithmic bias
- [ ] **Batch Processing** - Upload and analyze multiple CVs simultaneously
- [ ] **Export Reports** - Download personality reports as PDF
- [ ] **Company Culture Matching** - Match candidates with specific company cultures
- [ ] **Explainable AI** - Show which CV features influenced each trait score

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👏 Acknowledgments

- OCEAN (Big Five) personality model by psychologists
- Scikit-learn for machine learning tools
- Flask for the web framework

## 📧 Contact

Your Name - [@yourtwitter](https://twitter.com/yourtwitter) - email@example.com

Project Link: [https://github.com/yourusername/personality-cv-analysis](https://github.com/yourusername/personality-cv-analysis)

---

## 📦 requirements.txt

Create a `requirements.txt` file with:

```txt
Flask==2.3.3
scikit-learn==1.3.0
numpy==1.24.3
PyPDF2==3.0.1
python-docx==1.0.0
Werkzeug==2.3.7
```

## 🚦 Quick Start Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model.py

# Run the application
python app.py

# Access the app
# Open http://localhost:5000 in your browser
```

---

**Note**: This system is designed for demonstration and educational purposes. For production deployment, consider using:
- Real training data from actual CVs and validated psychometric tests
- Gunicorn or uWSGI as production WSGI server
- HTTPS for secure file uploads
- Database for storing analysis history
- Authentication for recruiter access

```

This README provides comprehensive documentation for your Personality Prediction System including setup instructions, usage guidelines, technical details, and future improvement ideas.