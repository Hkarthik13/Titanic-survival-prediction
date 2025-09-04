import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from flask import Flask, render_template, request
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Load and preprocess the data
def load_and_preprocess_data(file_path):
    df = pd.read_excel(file_path)
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    df['Fare'].fillna(df['Fare'].median(), inplace=True)
    df.drop(['Cabin', 'Ticket', 'Name', 'PassengerId'], axis=1, inplace=True)
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    return df

# Train the model
def train_model(df):
    X = df.drop('Survived', axis=1)
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    return model, scaler, X.columns

# Load data and train model globally
file_path = 'Titanic-Dataset.xlsx'
try:
    df = load_and_preprocess_data(file_path)
    model, scaler, feature_names = train_model(df)
except FileNotFoundError:
    print("Error: Titanic-Dataset.xlsx not found.")
    exit()

# Home route
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            # Get form data
            pclass = int(request.form['pclass'])
            sex = request.form['sex']
            age = float(request.form['age'])
            sibsp = int(request.form['sibsp'])
            parch = int(request.form['parch'])
            fare = float(request.form['fare'])
            embarked = request.form['embarked']
            
            # Create input array for prediction
            input_data = np.array([[pclass, 0 if sex == 'male' else 1, age, sibsp, parch, fare, 
                                  {'S': 0, 'C': 1, 'Q': 2}[embarked]]])
            input_scaled = scaler.transform(input_data)
            
            # Predict
            prediction = model.predict(input_scaled)[0]
            prediction_text = 'Survived' if prediction == 1 else 'Did Not Survive'
            
            # Prepare person details for display
            person_details = {
                'pclass': f"{pclass}st Class" if pclass == 1 else f"{pclass}nd Class" if pclass == 2 else f"{pclass}rd Class",
                'sex': sex.capitalize(),
                'age': age,
                'sibsp': sibsp,
                'parch': parch,
                'fare': f"£{fare:.2f}",
                'embarked': {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}[embarked]
            }
            
            return render_template('index.html', prediction=prediction_text, person_details=person_details)
        except Exception as e:
            return render_template('index.html', prediction=f"Error: {str(e)}")
    
    # GET request: render empty form
    return render_template('index.html', prediction=None, person_details=None)

if __name__ == '__main__':
    app.run(debug=True)