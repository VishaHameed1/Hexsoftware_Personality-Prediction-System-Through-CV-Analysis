from flask import Flask, render_template, request, jsonify
import pickle
import PyPDF2
import docx
import re
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model and vectorizer
try:
    model = pickle.load(open('model.pkl', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    print("✅ Model and vectorizer loaded successfully")
except FileNotFoundError:
    print("⚠️ Model files not found. Running in demo mode.")
    model = None
    vectorizer = None

def clean_text(text):
    """Clean and preprocess text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_text_from_pdf(file):
    """Extract text from PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
        return text.strip()
    except Exception as e:
        raise Exception(f"PDF extraction failed: {str(e)}")

def extract_text_from_docx(file):
    """Extract text from DOCX file"""
    try:
        doc = docx.Document(file)
        text = ""
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text += paragraph.text.strip() + " "
        return text.strip()
    except Exception as e:
        raise Exception(f"DOCX extraction failed: {str(e)}")

def extract_text_from_txt(file):
    """Extract text from TXT file"""
    try:
        return file.read().decode('utf-8')
    except UnicodeDecodeError:
        return file.read().decode('latin-1')

def extract_text(file_path):
    """Extract text from CV based on file extension"""
    filename = file_path.lower()
    
    if filename.endswith('.pdf'):
        with open(file_path, 'rb') as f:
            return extract_text_from_pdf(f)
    elif filename.endswith('.docx'):
        return extract_text_from_docx(file_path)
    elif filename.endswith('.txt'):
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        raise Exception("Unsupported file format. Please upload PDF, DOCX, or TXT")

def predict_personality_traits(text):
    """Predict OCEAN personality traits from CV text"""
    if model is None or vectorizer is None:
        # Demo mode - return random-like but based on text length/indicators
        text = text.lower()
        
        # Simple rule-based prediction for demo
        openness = 0.5
        conscientiousness = 0.5
        extraversion = 0.5
        agreeableness = 0.5
        emotional_stability = 0.5
        
        # Keywords mapping
        if any(word in text for word in ['creative', 'innovative', 'art', 'design', 'explore']):
            openness += 0.3
        if any(word in text for word in ['organized', 'deadline', 'achievement', 'certified', 'detail']):
            conscientiousness += 0.3
        if any(word in text for word in ['team', 'lead', 'present', 'speak', 'collaborate']):
            extraversion += 0.3
        if any(word in text for word in ['help', 'support', 'assist', 'customer', 'service']):
            agreeableness += 0.3
        if any(word in text for word in ['calm', 'pressure', 'crisis', 'stress', 'stable']):
            emotional_stability += 0.2
            
        # Normalize between 0 and 1
        scores = np.clip([openness, conscientiousness, extraversion, 
                         agreeableness, emotional_stability], 0, 1)
        
        # Convert to regular Python float (not numpy)
        scores = [float(score) for score in scores]
    else:
        # Use actual ML model
        text_clean = clean_text(text)
        vec = vectorizer.transform([text_clean])
        scores = model.predict(vec)[0]
        # Ensure scores are Python floats
        if hasattr(scores, 'tolist'):
            scores = scores.tolist()
        elif isinstance(scores, np.ndarray):
            scores = scores.tolist()
    
    traits = ['Openness', 'Conscientiousness', 'Extraversion', 
              'Agreeableness', 'Emotional Stability']
    
    # Round to 3 decimal places safely
    rounded_scores = {}
    for i, trait in enumerate(traits):
        rounded_scores[trait] = round(float(scores[i]), 3)
    
    return rounded_scores

def get_personality_description(scores):
    """Generate personality description based on scores"""
    descriptions = {}
    
    if scores['Openness'] > 0.7:
        descriptions['Openness'] = "Highly creative, curious, enjoys new experiences"
    elif scores['Openness'] > 0.4:
        descriptions['Openness'] = "Balanced, practical but open to new ideas"
    else:
        descriptions['Openness'] = "Prefers routine, conventional, practical"
    
    if scores['Conscientiousness'] > 0.7:
        descriptions['Conscientiousness'] = "Highly organized, reliable, achievement-oriented"
    elif scores['Conscientiousness'] > 0.4:
        descriptions['Conscientiousness'] = "Moderately organized, dependable"
    else:
        descriptions['Conscientiousness'] = "Flexible, spontaneous, less structured"
    
    if scores['Extraversion'] > 0.7:
        descriptions['Extraversion'] = "Outgoing, energetic, enjoys social interaction"
    elif scores['Extraversion'] > 0.4:
        descriptions['Extraversion'] = "Balanced, comfortable in social situations"
    else:
        descriptions['Extraversion'] = "Reserved, prefers independent work"
    
    if scores['Agreeableness'] > 0.7:
        descriptions['Agreeableness'] = "Cooperative, compassionate, team player"
    elif scores['Agreeableness'] > 0.4:
        descriptions['Agreeableness'] = "Generally cooperative and friendly"
    else:
        descriptions['Agreeableness'] = "Competitive, direct, challenging"
    
    if scores['Emotional Stability'] > 0.7:
        descriptions['Emotional Stability'] = "Calm, resilient, handles pressure well"
    elif scores['Emotional Stability'] > 0.4:
        descriptions['Emotional Stability'] = "Moderately stable, handles normal stress"
    else:
        descriptions['Emotional Stability'] = "Sensitive, may need support under pressure"
    
    return descriptions

def get_job_recommendations(scores):
    """Suggest suitable job roles based on personality profile"""
    recommendations = []
    
    if scores['Openness'] > 0.6:
        recommendations.extend(['Creative Director', 'Product Designer', 'Researcher'])
    if scores['Conscientiousness'] > 0.6:
        recommendations.extend(['Project Manager', 'Accountant', 'Quality Analyst'])
    if scores['Extraversion'] > 0.6:
        recommendations.extend(['Sales Manager', 'Business Development', 'Public Relations'])
    if scores['Agreeableness'] > 0.6:
        recommendations.extend(['HR Specialist', 'Counselor', 'Customer Success'])
    if scores['Emotional Stability'] > 0.6:
        recommendations.extend(['Emergency Responder', 'Air Traffic Controller'])
    
    return list(set(recommendations))[:5]  # Top 5 unique recommendations

@app.route('/')
def index():
    """Home page with upload form"""
    return render_template('upload.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Process uploaded CV and predict personality"""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return render_template('result.html', 
                                 error="Please select a file to upload")
        
        file = request.files['file']
        
        if file.filename == '':
            return render_template('result.html', 
                                 error="No file selected")
        
        # Save file temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Extract text from CV
        cv_text = extract_text(filepath)
        
        if not cv_text or len(cv_text.strip()) < 50:
            return render_template('result.html', 
                                 error="Could not extract sufficient text from CV. Please ensure it contains readable content.")
        
        # Clean up temporary file
        os.remove(filepath)
        
        # Predict personality traits
        personality_scores = predict_personality_traits(cv_text)
        
        # Get descriptions and job recommendations
        descriptions = get_personality_description(personality_scores)
        recommendations = get_job_recommendations(personality_scores)
        
        # Calculate dominant trait
        dominant_trait = max(personality_scores, key=personality_scores.get)
        
        # Convert scores to percentage for display
        scores_percent = {k: f"{v*100:.1f}%" for k, v in personality_scores.items()}
        
        return render_template('result.html',
                             scores=personality_scores,
                             scores_percent=scores_percent,
                             descriptions=descriptions,
                             recommendations=recommendations,
                             dominant_trait=dominant_trait,
                             text_preview=cv_text[:500] + "..." if len(cv_text) > 500 else cv_text)
    
    except Exception as e:
        return render_template('result.html', 
                             error=f"Error processing CV: {str(e)}")

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint for personality prediction"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        cv_text = extract_text(filepath)
        os.remove(filepath)
        
        if not cv_text:
            return jsonify({'error': 'Could not extract text from CV'}), 400
        
        personality_scores = predict_personality_traits(cv_text)
        
        return jsonify({
            'status': 'success',
            'personality_traits': personality_scores,
            'dominant_trait': max(personality_scores, key=personality_scores.get),
            'text_length': len(cv_text)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)