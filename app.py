import os
import pickle
import pandas as pd
from flask import Flask, render_template, request, jsonify
from database import db, PredictionRecord
from sklearn.base import TransformerMixin, BaseEstimator

# Define the custom transformer needed to unpickle the model if Naive Bayes was chosen
class DenseTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None, **fit_params):
        return self
    def transform(self, X, y=None, **fit_params):
        return X.toarray() if hasattr(X, "toarray") else X

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///wellness.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

# Load model and encoder
MODEL_PATH = os.path.join('models', 'best_model_pipeline.pkl')
ENCODER_PATH = os.path.join('models', 'label_encoder.pkl')

pipeline = None
label_encoder = None

def load_models():
    global pipeline, label_encoder
    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
        with open(MODEL_PATH, 'rb') as f:
            pipeline = pickle.load(f)
        with open(ENCODER_PATH, 'rb') as f:
            label_encoder = pickle.load(f)
        print("Models loaded successfully.")
    else:
        print("Warning: Models not found. Please train models first.")

load_models()

with app.app_context():
    db.create_all()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not pipeline or not label_encoder:
        return jsonify({'error': 'Model not loaded. Train the model first.'}), 500

    try:
        data = request.json
        
        # Create a DataFrame from the input
        # Note: Must match exactly the columns used during training
        input_data = pd.DataFrame([{
            'Age': int(data['Age']),
            'Gender': data['Gender'],
            'Sleep_Hours': float(data['Sleep_Hours']),
            'Physical_Activity': data['Physical_Activity'],
            'Screen_Time': float(data['Screen_Time']),
            'Social_Media_Usage': data['Social_Media_Usage'],
            'Study_Hours': float(data['Study_Hours']),
            'Academic_Attendance': float(data['Academic_Attendance']),
            'Exam_Stress_Level': data['Exam_Stress_Level'],
            'Mood_Swings': data['Mood_Swings'],
            'Anxiety_Level': data['Anxiety_Level'],
            'Self_Esteem_Score': int(data['Self_Esteem_Score']),
            'Feeling_Lonely': data['Feeling_Lonely'],
            'Family_Support': data['Family_Support'],
            'Num_Close_Friends': int(data['Num_Close_Friends']),
            'Bullying_Experience': data['Bullying_Experience'],
            'Relationship_Issues': data['Relationship_Issues'],
            'Diet_Quality': data['Diet_Quality'],
            'Smoking_Alcohol_Habits': data['Smoking_Alcohol_Habits'],
            'Exercise_Frequency': int(data['Exercise_Frequency'])
        }])

        # Predict
        prediction_encoded = pipeline.predict(input_data)[0]
        prediction_label = label_encoder.inverse_transform([prediction_encoded])[0]

        # Save to database
        record = PredictionRecord(
            age=int(data['Age']),
            gender=data['Gender'],
            sleep_hours=float(data['Sleep_Hours']),
            physical_activity=data['Physical_Activity'],
            screen_time=float(data['Screen_Time']),
            social_media_usage=data['Social_Media_Usage'],
            study_hours=float(data['Study_Hours']),
            academic_attendance=float(data['Academic_Attendance']),
            exam_stress_level=data['Exam_Stress_Level'],
            mood_swings=data['Mood_Swings'],
            anxiety_level=data['Anxiety_Level'],
            self_esteem_score=int(data['Self_Esteem_Score']),
            feeling_lonely=data['Feeling_Lonely'],
            family_support=data['Family_Support'],
            num_close_friends=int(data['Num_Close_Friends']),
            bullying_experience=data['Bullying_Experience'],
            relationship_issues=data['Relationship_Issues'],
            diet_quality=data['Diet_Quality'],
            smoking_alcohol_habits=data['Smoking_Alcohol_Habits'],
            exercise_frequency=int(data['Exercise_Frequency']),
            prediction=prediction_label
        )
        db.session.add(record)
        db.session.commit()

        return jsonify({'prediction': prediction_label})

    except Exception as e:
        print("Error during prediction:", str(e))
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
