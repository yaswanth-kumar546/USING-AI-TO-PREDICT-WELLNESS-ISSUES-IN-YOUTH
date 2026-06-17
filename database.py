from flask_sqlalchemy import SQLAlchemy
import datetime

db = SQLAlchemy()

class PredictionRecord(db.Model):
    __tablename__ = 'predictions'

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    
    # Personal Factors
    age = db.Column(db.Integer)
    gender = db.Column(db.String(50))
    sleep_hours = db.Column(db.Float)
    physical_activity = db.Column(db.String(50))
    screen_time = db.Column(db.Float)
    social_media_usage = db.Column(db.String(50))

    # Academic Factors
    study_hours = db.Column(db.Float)
    academic_attendance = db.Column(db.Float)
    exam_stress_level = db.Column(db.String(50))

    # Emotional Factors
    mood_swings = db.Column(db.String(50))
    anxiety_level = db.Column(db.String(50))
    self_esteem_score = db.Column(db.Integer)
    feeling_lonely = db.Column(db.String(50))

    # Social Factors
    family_support = db.Column(db.String(50))
    num_close_friends = db.Column(db.Integer)
    bullying_experience = db.Column(db.String(50))
    relationship_issues = db.Column(db.String(50))

    # Lifestyle Factors
    diet_quality = db.Column(db.String(50))
    smoking_alcohol_habits = db.Column(db.String(50))
    exercise_frequency = db.Column(db.Integer)

    # Result
    prediction = db.Column(db.String(50))
    
    def __init__(self, **kwargs):
        super(PredictionRecord, self).__init__(**kwargs)
