from flask import Flask, request, jsonify, render_template, url_for, request
import pickle
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from utils.inference import predict

# Import dataset 
'''df = pd.read_csv('data/cleaned_data.csv')
print(df.head())


# Label Encoding
le = LabelEncoder()
df['product'] = le.fit_transform(df['product'])'''

application = Flask(__name__)

@application.route('/')
def home():
    return render_template('index.html')

@application.route('/predict',methods=['POST'])
def predict_data():
    product = request.form['product']
    forecast3 = request.form['forecast3']
    forecast6 = request.form['forecast6']
    forecast9 = request.form['forecast9']
    sales1 = request.form['sales1']
    sales3 = request.form['sales3']
    sales6 = request.form['sales6']
    sales9 = request.form['sales9']
    perf6 = request.form['perf6']
    perf12 = request.form['perf12']

    # Create dictionary from form data
    input_data = {
        'product': str(request.form['product']),
        'forecast3': float(request.form['forecast3']),
        'forecast6': float(request.form['forecast6']),
        'forecast9': float(request.form['forecast9']),
        'sales1': float(request.form['sales1']),
        'sales3': float(request.form['sales3']),
        'sales6': float(request.form['sales6']),
        'sales9': float(request.form['sales9']),
        'perf6': float(request.form['perf6']),
        'perf12': float(request.form['perf12'])
    }
    
    # Use the shared prediction logic
    # This handles feature alignment (filling missing cols) and preprocessing
    predictions = predict(input_data)
    
    # Map result to int (needed for index.html logic)
    # index.html expects: {% if prediction_text == 0 %} ...
    result_val = int(predictions[0])
    
    return render_template('index.html', prediction_text=result_val)
    
if __name__ == '__main__':
	application.run(host="0.0.0.0")
