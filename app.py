from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model/titanic_survival_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get form inputs
    features = [x for x in request.form.values()]
    
    # Convert inputs
    pclass = int(features[0])
    sex = 1 if features[1].lower() == 'male' else 0
    age = float(features[2])
    fare = float(features[3])
    embarked = 0 if features[4].lower() == 'c' else (1 if features[4].lower() == 'q' else 2)

    final_features = np.array([pclass, sex, age, fare, embarked]).reshape(1, -1)
    
    prediction = model.predict(final_features)[0]
    result = "Survived" if prediction == 1 else "Did Not Survive"
    
    return render_template('index.html', prediction_text=f'Passenger Prediction: {result}')

if __name__ == "__main__":
    app.run(debug=True)
