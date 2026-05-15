from flask import Flask, request, render_template, redirect, url_for, session, flash, jsonify, send_from_directory
from flask_sqlalchemy import SQLAlchemy
import tensorflow as tf
import numpy as np
from PIL import Image
import io, json, os, datetime, base64, random, urllib.request

app = Flask(__name__)
app.secret_key = 'bca_final_project_secure_key_2026'
app.config['UPLOAD_FOLDER'] = 'static/uploads/journal'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///plant_app.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- DATABASE MODELS ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    interest = db.Column(db.String(50), default='All')
    planting_stage = db.Column(db.Integer, default=0)
    journal = db.Column(db.Text, default='{}') # Stored as a JSON string

class AuthLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    action = db.Column(db.String(10), nullable=False)  # 'LOGIN' or 'LOGOUT'
    timestamp = db.Column(db.DateTime, default=datetime.datetime.now)

# Initialize Database Tables
with app.app_context():
    db.create_all()

# --- DATA PERSISTENCE HELPERS ---
def load_data(file):
    if not os.path.exists(file): return [] if 'history' in file else {}
    with open(file, 'r') as f:
        try:
            return json.load(f)
        except:
            return [] if 'history' in file else {}

def save_data(file, data):
    with open(file, 'w') as f:
        json.dump(data, f, indent=4)

# --- AI MODEL CONFIGURATION (38 CLASSES) ---
CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry___Powdery_mildew', 'Cherry___healthy', 
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust', 'Corn___Northern_Leaf_Blight', 'Corn___healthy',
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

# Load Model once at startup for better performance
try:
    MODEL = tf.keras.models.load_model('plant_disease_model.h5')
except Exception as e:
    print(f"CRITICAL ERROR: Could not load 'plant_disease_model.h5'. Ensure the file is in the project root. {e}")
    MODEL = None

# --- EXPANDED KNOWLEDGE BASE ---
DISEASE_INFO = {
    "Healthy": {
        "cause": "Optimal growth conditions, balanced nutrients, and effective pest management.",
        "cure": "Maintain current care. Continue regular monitoring for early signs of pests or nutrient deficiency."
    },
    "Scab": {
        "cause": "Fungal infection (Venturia inaequalis) favored by cool, wet spring weather.",
        "cure": "Rake and destroy fallen leaves. Apply fungicides containing captan or sulfur during the budding stage."
    },
    "Rot": {
        "cause": "Bacterial or fungal pathogens causing tissue decay, often due to poor drainage or excess moisture.",
        "cure": "Improve soil drainage and reduce watering. Remove affected parts and apply copper-based sprays."
    },
    "Rust": {
        "cause": "Fungal pathogens (Pucciniales) spreading via airborne spores in high humidity.",
        "cure": "Remove infected leaves. Use Neem oil or sulfur-based fungicides. Increase spacing between plants for airflow."
    },
    "Blight": {
        "cause": "Fast-spreading fungal/bacterial infection (e.g., Phytophthora) triggered by wet conditions.",
        "cure": "Prune infected branches immediately. Apply protective copper fungicides and avoid overhead watering."
    },
    "Spot": {
        "cause": "Fungal or bacterial pathogens causing necrotic lesions, often spread by water splashing.",
        "cure": "Remove spotted leaves. Apply organic fungicides and mulch the soil to prevent spore splash-back."
    },
    "Virus": {
        "cause": "Systemic pathogens usually spread by insects like aphids or through contaminated tools.",
        "cure": "No chemical cure. Remove and destroy the entire plant to prevent spread. Focus on controlling insect vectors."
    },
    "Mold": {
        "cause": "Fungal growth (e.g., Oidium) thriving in high humidity with poor air circulation.",
        "cure": "Apply potassium bicarbonate or milk sprays. Thin out foliage to improve sunlight and air penetration."
    },
    "Mite": {
        "cause": "Infestation by tiny arachnids (Spider Mites) that suck sap, common in hot, dry weather.",
        "cure": "Increase humidity around the plant. Spray with insecticidal soap or miticides like Abamectin."
    },
    "Default": {
        "cause": "This condition is often a result of environmental stress combined with opportunistic fungal or bacterial infections. Factors like nutrient deficiencies, irregular watering, or pest damage can weaken the plant's immune system.",
        "cure": "Clean all gardening tools with a 10% bleach solution to prevent spreading the infection. Treat the plant with a broad-spectrum fungicide and provide a balanced liquid fertilizer to help the plant recover its strength and immunity."
    }    
}

# --- QUICK TIPS CONTENT ---
QUICK_TIPS = {
    "All": [
        "Water early in the morning to prevent fungal growth.",
        "Check soil moisture by sticking your finger 1 inch deep.",
        "Keep your gardening tools clean to prevent disease spread.",
        "Ensure plants have enough space for air circulation."
    ],
    "Fruits": [
        "Most fruit trees need at least 6-8 hours of direct sunlight.",
        "Mulching helps fruit trees maintain consistent moisture.",
        "Regular pruning improves fruit quality and tree health.",
        "Avoid high-nitrogen fertilizer late in the season for fruit trees."
    ],
    "Vegetables": [
        "Rotate where you plant tomatoes each year to avoid blight.",
        "Water the base of vegetable plants, not the leaves.",
        "Harvest your vegetables regularly to encourage more production.",
        "Leafy greens need nitrogen; root veggies prefer phosphorus."
    ]
}

# --- AUTHENTICATION ROUTES ---

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        pwd = request.form['password']
        user = User.query.filter_by(email=email).first()
        
        if not user:
            flash("Incorrect username")
        elif user.password != pwd:
            flash("Incorrect password")
        else:
            session['user'] = email
            session['name'] = user.name
            session['user_id'] = user.id
            
            # Record Login History
            db.session.add(AuthLog(user_id=user.id, action='LOGIN'))
            db.session.commit()
            
            if email == 'admin@gmail.com':
                return redirect(url_for('admin'))
            return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form['email']
        name = request.form['name']
        password = request.form['password']
        if User.query.filter_by(email=email).first():
            flash("Email already registered.")
        else:
            new_user = User(name=name, email=email, password=password)
            db.session.add(new_user)
            db.session.commit()
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    if 'user_id' in session:
        # Record Logout History
        db.session.add(AuthLog(user_id=session['user_id'], action='LOGOUT'))
        db.session.commit()
    session.clear()
    return redirect(url_for('login'))

# --- MAIN FUNCTIONAL ROUTES ---

@app.route('/')
def index():
    if 'user' not in session: return redirect(url_for('login'))
    
    all_history = load_data('history.json')
    user_history = [item for item in all_history if item.get('user') == session['user']]
    recent_scans = sorted(user_history, key=lambda x: x['date'], reverse=True)[:3] # Get last 3 scans

    # Personalized Tips Logic
    user = User.query.filter_by(email=session['user']).first()
    user_interest = user.interest if user else 'All'
    tips = random.sample(QUICK_TIPS.get(user_interest, QUICK_TIPS['All']), 2)

    return render_template('index.html', name=session.get('name'), 
                           recent_scans=recent_scans, interest=user_interest, tips=tips)

@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session: return redirect(url_for('login'))
    if 'file' not in request.files: return redirect(url_for('index'))
    
    file = request.files['file']
    img_bytes = file.read()

    if MODEL is None:
        return "AI Model not loaded on server. Please check 'plant_disease_model.h5'.", 500
    
    # Process Image and Predict
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB').resize((224,224))
    img_array = np.expand_dims(np.array(img)/255.0, axis=0)
    prediction = MODEL.predict(img_array)
    
    # Process Result
    pred_idx = np.argmax(prediction)
    pred_class = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else "Unknown Disease"
    clean_name = pred_class.replace('___', ' ').replace('_', ' ')
    
    # Precise Cause/Cure Mapping
    lower_name = clean_name.lower()
    info_key = "Default" # Start with default
    
    if "healthy" in lower_name:
        info_key = "Healthy"
    else:
        for key in DISEASE_INFO.keys():
            if key.lower() != "healthy" and key.lower() != "default" and key.lower() in lower_name:
                info_key = key
                break

    # Fallback for specific model outputs like 'Haunglongbing' or 'Esca'
    cause_text = DISEASE_INFO.get(info_key, {}).get('cause', "Unknown environmental stress or specific pathogen.")
    cure_text = DISEASE_INFO.get(info_key, {}).get('cure', "Monitor the plant closely and consult a local agricultural expert.")
    
    # Save to History
    history = load_data('history.json')
    history.append({
        'date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        'user': session['user'],
        'plant': clean_name.split(' ')[0],
        'status': 'Healthy' if 'healthy' in lower_name else 'Diseased'
    })
    save_data('history.json', history)

    # Convert image to base64 for display
    encoded_img = base64.b64encode(img_bytes).decode()
    
    # Fetch recent scans for display on the dashboard after prediction
    all_history = load_data('history.json')
    user_history = [item for item in all_history if item.get('user') == session['user']]
    recent_scans = sorted(user_history, key=lambda x: x['date'], reverse=True)[:3] # Get last 3 scans

    # Personalized Tips Logic
    user = User.query.filter_by(email=session['user']).first()
    user_interest = user.interest if user else 'All'
    tips = random.sample(QUICK_TIPS.get(user_interest, QUICK_TIPS['All']), 2)

    return render_template('index.html', 
                           prediction_made=True, 
                           uploaded_image=f"data:image/jpeg;base64,{encoded_img}",
                           plant=clean_name, 
                           cause=cause_text,
                           cure=cure_text,
                           name=session.get('name'),
                           recent_scans=recent_scans,
                           interest=user_interest,
                           tips=tips) # Pass personalized content

@app.route('/history')
def history():
    if 'user' not in session: return redirect(url_for('login'))
    all_history = load_data('history.json')
    user_history = [item for item in all_history if item.get('user') == session['user']]
    return render_template('history.html', history=user_history, name=session.get('name'))

@app.route('/analytics')
def analytics():
    if 'user' not in session: return redirect(url_for('login'))
    all_history = load_data('history.json')
    user_data = [item for item in all_history if item.get('user') == session['user']]
    
    stats = {'Healthy': 0, 'Diseased': 0}
    for item in user_data:
        stats[item.get('status', 'Diseased')] += 1
        
    return render_template('analytics.html', stats=stats, name=session.get('name'))

@app.route('/settings', methods=['GET', 'POST'])
def settings():
    if 'user' not in session: return redirect(url_for('login'))
    user = User.query.filter_by(email=session['user']).first()

    if request.method == 'POST':
        if 'delete_account' in request.form:
            db.session.delete(user)
            db.session.commit()
            session.clear()
            flash("Account deleted successfully.")
            return redirect(url_for('login'))

        user.name = request.form['name']
        user.interest = request.form.get('interest', 'All')
        if request.form['password']:
            user.password = request.form['password']
        
        db.session.commit()
        session['name'] = request.form['name']
        flash("Profile updated successfully!")
        return redirect(url_for('settings'))

    return render_template('settings.html', 
                           name=session.get('name'),
                           interest=user.interest if user else 'All')

@app.route('/chat', methods=['GET', 'POST'])
def chat():
    if 'user' not in session: return redirect(url_for('login'))
    if request.method == 'POST':
        data = request.get_json()
        user_msg = data.get('message', '')
        # This is where the AI logic lives. For now, we simulate a 'Plant Doctor' response.
        bot_response = f"As your Plant Doctor, I've noted your query: '{user_msg}'. Most plant health issues stem from improper soil pH or irregular watering. Have you checked the moisture levels recently? You can also upload a photo on the Dashboard for a specific diagnosis."
        return jsonify({'response': bot_response})
    return render_template('chat.html', name=session.get('name'))

@app.route('/guide')
def guide():
    if 'user' not in session: return redirect(url_for('login'))
    user = User.query.filter_by(email=session['user']).first()
    return render_template('guide.html', 
                           name=session.get('name'), 
                           stage=user.planting_stage if user else 0,
                           journal=json.loads(user.journal) if user and user.journal else {})

@app.route('/update_progress', methods=['POST'])
def update_progress():
    if 'user' not in session: return jsonify({'error': 'Unauthorized'}), 401
    data = request.get_json()
    user = User.query.filter_by(email=session['user']).first()
    if user:
        user.planting_stage = data.get('stage', 0)
        db.session.commit()
    return jsonify({'success': True})

@app.route('/upload_journal', methods=['POST'])
def upload_journal():
    if 'user' not in session: return redirect(url_for('login'))
    if 'file' not in request.files: return redirect(url_for('guide'))
    
    file = request.files['file']
    stage = request.form.get('stage')
    email = session['user']
    
    if file:
        filename = f"{email.replace('@','_')}_stage_{stage}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        user = User.query.filter_by(email=email).first()
        if user:
            journal_data = json.loads(user.journal) if user.journal else {}
            journal_data[stage] = filename
            user.journal = json.dumps(journal_data)
            db.session.commit()
        
    return redirect(url_for('guide'))

@app.route('/get_weather', methods=['POST'])
def get_weather():
    if 'user' not in session: return jsonify({'error': 'Unauthorized'}), 401
    data = request.get_json()
    lat, lon = data.get('lat'), data.get('lon')
    
    try:
        # Using wttr.in for a no-API-key-required JSON weather feed
        url = f"https://wttr.in/{lat},{lon}?format=j1"
        with urllib.request.urlopen(url) as response:
            w_data = json.loads(response.read())
            current = w_data['current_condition'][0]
            temp = int(current['temp_C'])
            condition = current['weatherDesc'][0]['value']
            
            # Gardening Logic
            if temp > 28: 
                sugg, calendar = "🔥 High Heat", ["Okra", "Sweet Potatoes", "Eggplant", "Hot Peppers"]
            elif temp > 18: 
                sugg, calendar = "☀️ Peak Season", ["Tomatoes", "Cucumbers", "Corn", "Beans"]
            elif temp > 10: 
                sugg, calendar = "🌤️ Mild Growth", ["Carrots", "Lettuce", "Peas", "Beets"]
            else: 
                sugg, calendar = "❄️ Dormant Period", ["Garlic", "Onions", "Kale", "Spinach"]
            
            return jsonify({'temp': temp, 'condition': condition, 'suggestion': sugg, 'calendar': calendar})
    except Exception as e:
        print(f"Weather error: {e}")
        return jsonify({'temp': '--', 'condition': 'Unknown', 'suggestion': 'Fetch error', 'calendar': []})

@app.route('/diseases')
def diseases():
    if 'user' not in session: return redirect(url_for('login'))
    return render_template('diseases.html', name=session.get('name'), diseases=DISEASE_INFO)

@app.route('/admin')
def admin():
    if session.get('user') != 'admin@gmail.com':
        flash("Unauthorized access. Admin privileges required.")
        return redirect(url_for('index'))
        
    users = User.query.all()
    logs = AuthLog.query.order_by(AuthLog.timestamp.desc()).all()
    user_map = {user.id: user.name for user in users}
    all_scans = load_data('history.json')
    email_to_name = {user.email: user.name for user in users}
    return render_template('admin.html', users=users, logs=logs, user_map=user_map, scans=all_scans, email_to_name=email_to_name)

if __name__ == '__main__':
    app.run(debug=True, port=5001)