import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import re
import random
from collections import Counter

random.seed(42)
np.random.seed(42)

print("🔄 Generating BALANCED training data...")

# Sabhi traits ke liye EQUAL keywords
keywords = {
    'openness': {
        'high': ['creative', 'imaginative', 'curious', 'artistic', 'innovative', 'exploratory', 'open-minded', 'versatile', 'novel', 'original', 'unconventional', 'visionary', 'experimental', 'inventive', 'resourceful'],
        'low': ['practical', 'conventional', 'traditional', 'routine', 'standard', 'conservative', 'cautious', 'simple', 'direct', 'straightforward', 'familiar', 'proven', 'established', 'ordinary', 'common']
    },
    'conscientiousness': {
        'high': ['organized', 'disciplined', 'reliable', 'methodical', 'diligent', 'thorough', 'punctual', 'responsible', 'efficient', 'systematic', 'meticulous', 'orderly', 'structured', 'planned', 'deliberate'],
        'low': ['flexible', 'spontaneous', 'casual', 'relaxed', 'adaptable', 'easygoing', 'carefree', 'laid-back', 'unstructured', 'informal', 'improvised', 'unplanned', 'variable', 'fluid', 'dynamic']
    },
    'extraversion': {
        'high': ['outgoing', 'sociable', 'energetic', 'enthusiastic', 'talkative', 'dynamic', 'gregarious', 'confident', 'lively', 'passionate', 'expressive', 'warm', 'friendly', 'engaging', 'charismatic'],
        'low': ['reserved', 'quiet', 'introverted', 'solitary', 'thoughtful', 'calm', 'modest', 'humble', 'independent', 'focused', 'reflective', 'private', 'contemplative', 'subdued', 'restrained']
    },
    'agreeableness': {
        'high': ['cooperative', 'helpful', 'compassionate', 'friendly', 'understanding', 'supportive', 'courteous', 'empathetic', 'harmonious', 'patient', 'gracious', 'considerate', 'kind', 'gentle', 'tolerant'],
        'low': ['competitive', 'assertive', 'direct', 'challenging', 'ambitious', 'firm', 'strong-willed', 'determined', 'independent', 'bold', 'decisive', 'forceful', 'confident', 'driven', 'tenacious']
    },
    'stability': {
        'high': ['calm', 'resilient', 'composed', 'steady', 'balanced', 'patient', 'level-headed', 'cool', 'collected', 'stable', 'poised', 'centered', 'grounded', 'serene', 'tranquil'],
        'low': ['sensitive', 'passionate', 'emotional', 'intense', 'reactive', 'expressive', 'dramatic', 'lively', 'enthusiastic', 'responsive', 'fervent', 'ardent', 'zealous', 'impassioned', 'spirited']
    }
}

# Job roles with DIFFERENT dominant traits (sabhi traits ko cover karo)
job_roles = [
    # High Openness jobs
    ('Artist', [0.85, 0.40, 0.45, 0.60, 0.45]),
    ('Creative Director', [0.90, 0.50, 0.55, 0.50, 0.50]),
    ('UX Designer', [0.80, 0.60, 0.45, 0.65, 0.50]),
    
    # High Conscientiousness jobs  
    ('Accountant', [0.30, 0.90, 0.35, 0.55, 0.75]),
    ('Quality Auditor', [0.35, 0.85, 0.40, 0.55, 0.70]),
    ('Data Analyst', [0.50, 0.85, 0.40, 0.55, 0.65]),
    
    # High Extraversion jobs
    ('Sales Director', [0.55, 0.55, 0.90, 0.65, 0.60]),
    ('Public Relations', [0.60, 0.50, 0.85, 0.70, 0.55]),
    ('Event Manager', [0.65, 0.60, 0.85, 0.65, 0.55]),
    
    # High Agreeableness jobs
    ('HR Specialist', [0.55, 0.65, 0.55, 0.90, 0.65]),
    ('Counselor', [0.60, 0.55, 0.50, 0.85, 0.70]),
    ('Customer Success', [0.50, 0.60, 0.60, 0.85, 0.60]),
    
    # High Stability jobs
    ('Emergency Doctor', [0.45, 0.70, 0.50, 0.60, 0.90]),
    ('Air Traffic Controller', [0.35, 0.80, 0.45, 0.55, 0.85]),
    ('Crisis Manager', [0.55, 0.70, 0.55, 0.55, 0.85]),
    
    # Mixed profiles
    ('Software Engineer', [0.70, 0.75, 0.45, 0.55, 0.60]),
    ('Project Manager', [0.55, 0.80, 0.60, 0.60, 0.65]),
    ('Product Manager', [0.70, 0.70, 0.65, 0.60, 0.60]),
]

def generate_cv_text(profile_name, scores):
    """Generate CV with BALANCED trait representation"""
    
    cv_parts = []
    
    # Title
    cv_parts.append(f"{random.choice(['Experienced', 'Senior', 'Professional'])} {profile_name}")
    cv_parts.append("with expertise in")
    
    # Add EXACTLY 2 keywords from EACH trait based on score
    trait_keywords_selected = []
    
    for i, trait in enumerate(['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'stability']):
        score = scores[i]
        
        if score > 0.6:
            # High trait - select 2 high keywords
            selected = random.sample(keywords[trait]['high'], min(2, len(keywords[trait]['high'])))
            trait_keywords_selected.extend(selected)
        elif score < 0.4:
            # Low trait - select 2 low keywords
            selected = random.sample(keywords[trait]['low'], min(2, len(keywords[trait]['low'])))
            trait_keywords_selected.extend(selected)
        else:
            # Medium trait - 1 high + 1 low
            high_kw = random.choice(keywords[trait]['high'])
            low_kw = random.choice(keywords[trait]['low'])
            trait_keywords_selected.extend([high_kw, low_kw])
    
    # Shuffle to mix traits
    random.shuffle(trait_keywords_selected)
    cv_parts.append(", ".join(trait_keywords_selected[:8]))  # Use top 8
    
    # Add experience section BASED ON DOMINANT TRAIT
    dominant_idx = np.argmax(scores)
    dominant_trait = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'stability'][dominant_idx]
    
    experiences = {
        'openness': [
            f"Developed innovative solutions resulting in {random.randint(20, 100)}% growth",
            f"Created {random.randint(5, 20)} new products/features from concept to launch",
            f"Patented {random.randint(1, 5)} novel approaches in the industry"
        ],
        'conscientiousness': [
            f"Successfully delivered {random.randint(20, 100)} projects ahead of schedule",
            f"Improved operational efficiency by {random.randint(15, 50)}% through systematic processes",
            f"Maintained 99.{random.randint(1, 9)}% accuracy across {random.randint(1000, 10000)}+ transactions"
        ],
        'extraversion': [
            f"Generated ${random.randint(100, 1000)}K in new business through networking",
            f"Led teams of {random.randint(10, 50)} people across {random.randint(3, 10)} departments",
            f"Presented at {random.randint(10, 50)} industry conferences and events"
        ],
        'agreeableness': [
            f"Improved team satisfaction scores by {random.randint(20, 60)}%",
            f"Resolved {random.randint(100, 500)} customer/client conflicts successfully",
            f"Recognized {random.randint(2, 10)} times for outstanding collaboration"
        ],
        'stability': [
            f"Managed {random.randint(10, 50)} crisis situations successfully",
            f"Maintained performance during {random.randint(3, 15)} major organizational changes",
            f"Received {random.randint(2, 8)} awards for composure under pressure"
        ]
    }
    
    cv_parts.append(random.choice(experiences[dominant_trait]))
    
    # Add skills section
    skills_added = []
    for i, trait in enumerate(['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'stability']):
        if scores[i] > 0.6:
            skill_map = {
                'openness': ['Creative Thinking', 'Innovation', 'Design Thinking', 'Research'],
                'conscientiousness': ['Project Management', 'Quality Assurance', 'Process Optimization', 'Risk Management'],
                'extraversion': ['Public Speaking', 'Networking', 'Team Leadership', 'Sales Strategy'],
                'agreeableness': ['Conflict Resolution', 'Team Collaboration', 'Customer Relations', 'Mentoring'],
                'stability': ['Stress Management', 'Decision Making', 'Crisis Handling', 'Adaptability']
            }
            skills_added.extend(random.sample(skill_map[trait], 2))
    
    if skills_added:
        cv_parts.append(f"Core competencies: {', '.join(random.sample(skills_added, min(5, len(skills_added))))}")
    
    return ". ".join(cv_parts)

# Generate 2000 CVs (sabhi traits equally represent honge)
print("📝 Generating 2000 balanced CVs...")

cv_texts = []
scores_list = []

# 1. Job-based profiles (200 CVs)
for job_name, job_scores in job_roles:
    for _ in range(15):  # 15 variations per job
        # Add small variation
        variation = np.random.uniform(-0.1, 0.1, 5)
        scores = np.clip(job_scores + variation, 0, 1)
        cv = generate_cv_text(job_name, scores)
        cv_texts.append(cv)
        scores_list.append(scores)

# 2. Trait-specific profiles (500 CVs - har trait ke liye 100)
for trait_idx in range(5):  # har ek trait
    for level in ['high', 'low']:
        for _ in range(100):
            scores = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
            if level == 'high':
                scores[trait_idx] = random.uniform(0.75, 0.95)
            else:
                scores[trait_idx] = random.uniform(0.05, 0.25)
            
            # Baaki traits ko random but realistic
            for i in range(5):
                if i != trait_idx:
                    scores[i] = random.uniform(0.3, 0.7)
            
            trait_name = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Stability'][trait_idx]
            cv = generate_cv_text(f"{level} {trait_name}", scores)
            cv_texts.append(cv)
            scores_list.append(scores)

# 3. Random diverse profiles (1000 CVs)
for _ in range(1000):
    # Generate random scores with realistic distributions
    scores = np.array([
        random.uniform(0.1, 0.9),  # Openness
        random.uniform(0.1, 0.9),  # Conscientiousness
        random.uniform(0.1, 0.9),  # Extraversion
        random.uniform(0.1, 0.9),  # Agreeableness
        random.uniform(0.1, 0.9),  # Stability
    ])
    
    cv = generate_cv_text("Professional", scores)
    cv_texts.append(cv)
    scores_list.append(scores)

# Shuffle
combined = list(zip(cv_texts, scores_list))
random.shuffle(combined)
cv_texts, scores_list = zip(*combined)

X_texts = np.array(cv_texts)
y = np.array(scores_list)

print(f"✅ Generated {len(X_texts)} CVs")
print(f"\n📊 Distribution of each trait:")
for i, trait in enumerate(['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Stability']):
    print(f"  {trait}: mean={y[:,i].mean():.2f}, std={y[:,i].std():.2f}, min={y[:,i].min():.2f}, max={y[:,i].max():.2f}")

# Preprocess
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("\n🔍 Extracting features...")
X_processed = [preprocess_text(t) for t in X_texts]

vectorizer = TfidfVectorizer(
    max_features=800,
    ngram_range=(1, 2),
    stop_words='english',
    sublinear_tf=True
)

X = vectorizer.fit_transform(X_processed).toarray()
print(f"  Feature dimension: {X.shape[1]}")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
print("\n🤖 Training Random Forest...")
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

multi_model = MultiOutputRegressor(model)
multi_model.fit(X_train, y_train)

# Evaluate
y_pred_train = multi_model.predict(X_train)
y_pred_test = multi_model.predict(X_test)

traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Emotional Stability']

print("\n📊 Model Performance:")
print("  Training Set:")
for i, trait in enumerate(traits):
    r2 = r2_score(y_train[:, i], y_pred_train[:, i])
    print(f"    {trait}: R² = {r2:.3f}")

print("  Test Set:")
for i, trait in enumerate(traits):
    r2 = r2_score(y_test[:, i], y_pred_test[:, i])
    print(f"    {trait}: R² = {r2:.3f}")

# Test with different CV patterns
print("\n🧪 TESTING: Different CVs should give DIFFERENT dominant traits:")
test_cvs = [
    ("Creative Designer", "Creative designer passionate about art, innovation, and exploring new ideas. Imaginative and unconventional approach to problem-solving."),
    ("Project Manager", "Organized project manager with methodical approach. Disciplined and reliable, always meeting deadlines with thorough planning."),
    ("Sales Executive", "Outgoing sales executive, energetic and sociable. Thrives on networking and public speaking. Enthusiastic team player."),
    ("HR Specialist", "Helpful HR specialist, cooperative and understanding. Empathetic approach to employee relations. Supportive team member."),
    ("Emergency Responder", "Calm emergency responder, resilient under pressure. Steady and composed in crisis situations. Level-headed decision maker.")
]

print("\n🔮 Predictions for different CV types:")
for cv_name, cv_text in test_cvs:
    cv_processed = preprocess_text(cv_text)
    cv_vec = vectorizer.transform([cv_processed]).toarray()
    pred = multi_model.predict(cv_vec)[0]
    
    dominant = traits[np.argmax(pred)]
    print(f"\n  {cv_name}:")
    print(f"    {traits[0]}: {pred[0]:.2f}, {traits[1]}: {pred[1]:.2f}, {traits[2]}: {pred[2]:.2f}, {traits[3]}: {pred[3]:.2f}, {traits[4]}: {pred[4]:.2f}")
    print(f"    ✓ Dominant: {dominant}")

# Save
print("\n💾 Saving model...")
with open('model.pkl', 'wb') as f:
    pickle.dump(multi_model, f)

with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("✅ Model saved!")
print("\n🚀 Run: python app.py")