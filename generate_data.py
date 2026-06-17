import pandas as pd
import numpy as np

def generate_synthetic_data(num_samples=5000):
    np.random.seed(42)

    # Personal Factors
    age = np.random.randint(10, 25, num_samples)
    gender = np.random.choice(['Male', 'Female', 'Other'], num_samples, p=[0.48, 0.48, 0.04])
    sleep_hours = np.random.normal(7, 1.5, num_samples).clip(3, 12).round(1)
    physical_activity = np.random.choice(['Low', 'Moderate', 'High'], num_samples, p=[0.4, 0.4, 0.2])
    screen_time = np.random.normal(5, 2, num_samples).clip(1, 14).round(1)
    social_media_usage = np.random.choice(['Low', 'Moderate', 'High'], num_samples, p=[0.2, 0.5, 0.3])

    # Academic Factors
    study_hours = np.random.normal(4, 2, num_samples).clip(0, 12).round(1)
    academic_attendance = np.random.normal(85, 10, num_samples).clip(30, 100).round(1)
    exam_stress_level = np.random.choice(['Low', 'Moderate', 'High'], num_samples, p=[0.2, 0.4, 0.4])

    # Emotional Factors
    mood_swings = np.random.choice(['Yes', 'No'], num_samples, p=[0.4, 0.6])
    anxiety_level = np.random.choice(['Low', 'Moderate', 'High'], num_samples, p=[0.3, 0.4, 0.3])
    self_esteem_score = np.random.randint(1, 11, num_samples)  # 1 to 10
    feeling_lonely = np.random.choice(['Yes', 'No'], num_samples, p=[0.35, 0.65])

    # Social Factors
    family_support = np.random.choice(['Low', 'Moderate', 'High'], num_samples, p=[0.2, 0.3, 0.5])
    num_close_friends = np.random.randint(0, 15, num_samples)
    bullying_experience = np.random.choice(['Yes', 'No'], num_samples, p=[0.25, 0.75])
    relationship_issues = np.random.choice(['Yes', 'No'], num_samples, p=[0.3, 0.7])

    # Lifestyle Factors
    diet_quality = np.random.choice(['Poor', 'Average', 'Good'], num_samples, p=[0.3, 0.5, 0.2])
    smoking_alcohol_habits = np.random.choice(['Yes', 'No'], num_samples, p=[0.15, 0.85])
    exercise_frequency = np.random.randint(0, 8, num_samples)  # days per week

    # Calculate a latent risk score to determine target variable logically
    risk_score = np.zeros(num_samples)

    # Increase risk based on negative factors
    risk_score += np.where(sleep_hours < 6, 2, 0)
    risk_score += np.where(physical_activity == 'Low', 1, 0)
    risk_score += np.where(screen_time > 8, 2, 0)
    risk_score += np.where(social_media_usage == 'High', 1.5, 0)
    
    risk_score += np.where(exam_stress_level == 'High', 2, 0)
    risk_score += np.where(academic_attendance < 75, 1.5, 0)

    risk_score += np.where(mood_swings == 'Yes', 2, 0)
    risk_score += np.where(anxiety_level == 'High', 2.5, np.where(anxiety_level == 'Moderate', 1, 0))
    risk_score += np.where(self_esteem_score <= 4, 2, 0)
    risk_score += np.where(feeling_lonely == 'Yes', 2, 0)

    risk_score += np.where(family_support == 'Low', 2, 0)
    risk_score += np.where(num_close_friends <= 1, 1.5, 0)
    risk_score += np.where(bullying_experience == 'Yes', 3, 0)
    risk_score += np.where(relationship_issues == 'Yes', 1.5, 0)

    risk_score += np.where(diet_quality == 'Poor', 1.5, 0)
    risk_score += np.where(smoking_alcohol_habits == 'Yes', 2, 0)
    risk_score += np.where(exercise_frequency < 2, 1, 0)

    # Decrease risk based on positive factors
    risk_score -= np.where(family_support == 'High', 2, 0)
    risk_score -= np.where(self_esteem_score >= 8, 2, 0)
    risk_score -= np.where(physical_activity == 'High', 1.5, 0)
    risk_score -= np.where(sleep_hours >= 7.5, 1, 0)

    # Add some random noise
    risk_score += np.random.normal(0, 2, num_samples)

    # Bin into Low, Moderate, High
    # Let's see the distribution roughly: min is around -6, max is around 25+
    target = pd.cut(risk_score, bins=[-np.inf, 7, 15, np.inf], labels=['Low', 'Moderate', 'High'])

    df = pd.DataFrame({
        'Age': age,
        'Gender': gender,
        'Sleep_Hours': sleep_hours,
        'Physical_Activity': physical_activity,
        'Screen_Time': screen_time,
        'Social_Media_Usage': social_media_usage,
        'Study_Hours': study_hours,
        'Academic_Attendance': academic_attendance,
        'Exam_Stress_Level': exam_stress_level,
        'Mood_Swings': mood_swings,
        'Anxiety_Level': anxiety_level,
        'Self_Esteem_Score': self_esteem_score,
        'Feeling_Lonely': feeling_lonely,
        'Family_Support': family_support,
        'Num_Close_Friends': num_close_friends,
        'Bullying_Experience': bullying_experience,
        'Relationship_Issues': relationship_issues,
        'Diet_Quality': diet_quality,
        'Smoking_Alcohol_Habits': smoking_alcohol_habits,
        'Exercise_Frequency': exercise_frequency,
        'Mental_Wellness_Risk': target
    })

    return df

if __name__ == "__main__":
    import os
    print("Generating synthetic data...")
    df = generate_synthetic_data(5000)
    
    # Save the data
    os.makedirs('data', exist_ok=True)
    filepath = os.path.join('data', 'youth_mental_wellness_data.csv')
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}. Shape: {df.shape}")
    print("\nTarget Distribution:")
    print(df['Mental_Wellness_Risk'].value_counts(normalize=True))
