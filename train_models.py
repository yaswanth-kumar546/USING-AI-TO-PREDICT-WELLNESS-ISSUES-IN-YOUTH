import pandas as pd
import numpy as np
import os
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_and_evaluate():
    data_path = os.path.join('data', 'youth_mental_wellness_data.csv')
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path)

    # Separate Features and Target
    X = df.drop('Mental_Wellness_Risk', axis=1)
    y = df['Mental_Wellness_Risk']

    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()

    # Preprocessing pipelines for both numeric and categorical data
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])

    # Encode Target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Save target classes mapping
    target_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print("Target Mapping:", target_mapping)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    # Initialize models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, multi_class='multinomial'),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(eval_metric='mlogloss', random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'Naive Bayes': GaussianNB()
    }

    results = {}
    best_model_name = None
    best_f1 = 0
    best_pipeline = None

    print("\nTraining and Evaluating Models...")
    for name, model in models.items():
        # Create pipeline
        if name == 'Naive Bayes':
             # GaussianNB doesn't play well with sparse matrices from OneHotEncoder in some cases,
             # so we convert to dense array in a custom transformer if needed, but Pipeline usually handles it
             # Actually, sklearn GaussianNB doesn't support sparse inputs out of the box. Let's use a workaround or wrap it.
             # Easier: just use dense representation.
             pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                        ('to_dense', DenseTransformer()),
                                        ('classifier', model)])
        else:
             pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                        ('classifier', model)])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results[name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1_Score': f1
        }
        
        print(f"\n{name} Results:")
        print(f"Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
        # print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_pipeline = pipeline

    print("\n=================================")
    print(f"Best Model: {best_model_name} with F1-Score: {best_f1:.4f}")
    
    # Save the best pipeline and label encoder
    os.makedirs('models', exist_ok=True)
    with open('models/best_model_pipeline.pkl', 'wb') as f:
        pickle.dump(best_pipeline, f)
        
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
        
    # Save features info for the backend
    features_info = {
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols
    }
    with open('models/features_info.json', 'w') as f:
        json.dump(features_info, f)

    print("Model and preprocessors saved to models/ directory.")

from sklearn.base import TransformerMixin, BaseEstimator
class DenseTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None, **fit_params):
        return self
    def transform(self, X, y=None, **fit_params):
        return X.toarray() if hasattr(X, "toarray") else X

if __name__ == "__main__":
    train_and_evaluate()
