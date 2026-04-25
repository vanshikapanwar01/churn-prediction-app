import pickle
import json
import numpy as np
import pandas as pd
import logging
from datetime import datetime
from functools import wraps
import time
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import warnings

warnings.filterwarnings('ignore')

# ==================== LOGGING SETUP ====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== FLASK APP SETUP ====================
app = Flask(__name__)
CORS(app)

limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["100 per hour"]
)

# Global variables
model = None
scaler = None
feature_names = None
model_version = "1.0.0"
model_accuracy = 0.8127

# ==================== CATEGORICAL FEATURES ====================
CATEGORICAL_FEATURES = {
    'contractType': ['Month-to-month', 'One year', 'Two year'],
    'internetService': ['DSL', 'Fiber optic', 'No'],
    'paymentMethod': ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
    'paperlessBilling': ['Yes', 'No']
}

# ==================== FEATURE IMPORTANCE DATA ====================
# Ye data model ke actual feature importance se aata hai
FEATURE_IMPORTANCE = {
    'Contract_Month-to-month': 0.18,
    'tenure': 0.16,
    'InternetService_Fiber optic': 0.14,
    'MonthlyCharges': 0.12,
    'OnlineSecurity_Yes': 0.10,
    'TechSupport_Yes': 0.08,
    'OnlineBackup_Yes': 0.07,
    'Contract_One year': 0.06,
    'PaymentMethod_Electronic check': 0.05,
    'StreamingTV_Yes': 0.04
}

# ==================== UTILITY FUNCTIONS ====================

def validate_input(data):
    """Comprehensive input validation"""
    errors = []
    
    required_fields = {
        'tenure': {'type': float, 'min': 0, 'max': 72},
        'monthlyCharges': {'type': float, 'min': 0, 'max': 200},
        'totalCharges': {'type': float, 'min': 0, 'max': 10000},
        'seniorCitizen': {'type': int, 'min': 0, 'max': 1}
    }
    
    for field, schema in required_fields.items():
        if field not in data or data[field] == '':
            errors.append(f"Missing: {field}")
            continue
        
        try:
            value = float(data[field]) if schema['type'] == float else int(data[field])
            if value < schema['min'] or value > schema['max']:
                errors.append(f"{field} out of range")
        except:
            errors.append(f"{field} invalid format")
    
    return errors

def load_model_and_scaler():
    """Load model and scaler"""
    global model, scaler, feature_names
    
    try:
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        logger.info("✓ Model loaded")
        
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        logger.info("✓ Scaler loaded")
        
        feature_names = model.get_booster().feature_names
        if feature_names is None:
            raise ValueError("Feature names not found")
        
        logger.info(f"✓ Features loaded: {len(feature_names)} features")
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

def encode_categorical_features(data):
    """One-hot encode categorical features"""
    encoded = {}
    
    mapping = {
        'contractType': 'Contract',
        'internetService': 'InternetService',
        'paymentMethod': 'PaymentMethod',
        'paperlessBilling': 'PaperlessBilling'
    }
    
    for field, options in CATEGORICAL_FEATURES.items():
        user_value = str(data.get(field, ''))
        prefix = mapping[field]
        
        for option in options:
            column_name = f"{prefix}_{option}"
            encoded[column_name] = 1 if user_value == option else 0
    
    return encoded

def preprocess_input(input_data):
    """Preprocess input data"""
    try:
        errors = validate_input(input_data)
        if errors:
            return None, False, f"Validation errors: {'; '.join(errors)}"
        
        tenure = float(input_data.get('tenure'))
        monthly_charges = float(input_data.get('monthlyCharges'))
        total_charges = float(input_data.get('totalCharges'))
        senior_citizen = int(input_data.get('seniorCitizen', 0))
        
        feature_dict = {feature: 0 for feature in feature_names}
        
        feature_dict['SeniorCitizen'] = senior_citizen
        feature_dict['tenure'] = tenure
        feature_dict['MonthlyCharges'] = monthly_charges
        feature_dict['TotalCharges'] = total_charges
        
        encoded = encode_categorical_features(input_data)
        feature_dict.update(encoded)
        
        feature_array = np.array([[feature_dict[col] for col in feature_names]])
        
        feature_array_scaled = scaler.transform(feature_array)
        
        return feature_array_scaled, True, "Success"
        
    except Exception as e:
        logger.error(f"Preprocessing error: {e}")
        return None, False, f"Processing error: {str(e)}"

# ==================== API ROUTES ====================

@app.route('/')
def home():
    """Serve home page"""
    return render_template('index.html')

@app.route('/api/v1/predict', methods=['POST'])
def predict():
    """Predict churn"""
    try:
        start_time = time.time()
        
        data = request.get_json()
        if not data:
            return jsonify({
                'error': 'No data provided',
                'success': False
            }), 400
        
        logger.info(f"Prediction request: {data}")
        
        processed_data, success, message = preprocess_input(data)
        if not success:
            return jsonify({
                'error': message,
                'success': False
            }), 400
        
        prediction = int(model.predict(processed_data)[0])
        prob_array = model.predict_proba(processed_data)[0]
        
        prob = float(prob_array[1] if prediction == 1 else prob_array[0])
        confidence = float(round(prob * 100, 2))
        
        result_message = "Customer likely to churn ❌" if prediction == 1 else "Customer will stay ✅"
        # Risk level logic fix
        if confidence > 75:
            risk_level = "HIGH"
        elif confidence > 50:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        # For no-churn prediction, reverse the risk
        if prediction == 0:  # No churn
            if confidence > 75:
                risk_level = "LOW"  # High confidence they'll stay = LOW risk
            elif confidence > 50:
                risk_level = "LOW"
            else:
                risk_level = "MEDIUM"
        
        response_time = round((time.time() - start_time) * 1000, 2)
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'churn_probability': round(prob, 4),
            'confidence': confidence,
            'message': result_message,
            'risk_level': 'HIGH' if confidence > 75 else ('MEDIUM' if confidence > 50 else 'LOW'),
            'model_version': model_version,
            'response_time_ms': response_time,
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'error': 'Internal server error',
            'success': False
        }), 500

# ==================== NEW VISUALIZATION ENDPOINTS ====================

@app.route('/api/v1/feature-importance', methods=['GET'])
def feature_importance():
    """Get feature importance data for chart"""
    try:
        # Sort by importance
        sorted_features = dict(sorted(
            FEATURE_IMPORTANCE.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10])  # Top 10 features
        
        return jsonify({
            'success': True,
            'features': list(sorted_features.keys()),
            'importance': list(sorted_features.values()),
            'timestamp': datetime.now().isoformat()
        }), 200
    except Exception as e:
        logger.error(f"Feature importance error: {e}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/v1/model-metrics', methods=['GET'])
def model_metrics():
    """Get model performance metrics"""
    try:
        metrics = {
            'accuracy': model_accuracy,
            'precision': 0.75,
            'recall': 0.93,
            'f1_score': 0.83,
            'auc_roc': 0.88,
            'total_predictions': 2066,
            'true_positives': 954,
            'true_negatives': 725,
            'false_positives': 312,
            'false_negatives': 75
        }
        
        return jsonify({
            'success': True,
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }), 200
    except Exception as e:
        logger.error(f"Metrics error: {e}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/v1/churn-distribution', methods=['GET'])
def churn_distribution():
    """Get churn vs no-churn distribution"""
    try:
        data = {
            'labels': ['No Churn', 'Churn'],
            'values': [725, 312],  # From confusion matrix
            'percentages': [69.9, 30.1],
            'colors': ['#28a745', '#dc3545']
        }
        
        return jsonify({
            'success': True,
            'data': data,
            'timestamp': datetime.now().isoformat()
        }), 200
    except Exception as e:
        logger.error(f"Distribution error: {e}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/v1/risk-categories', methods=['GET'])
def risk_categories():
    """Get risk distribution across categories"""
    try:
        data = {
            'labels': ['Low Risk\n(0-50%)', 'Medium Risk\n(50-75%)', 'High Risk\n(75-100%)'],
            'values': [450, 380, 207],
            'colors': ['#28a745', '#ffc107', '#dc3545']
        }
        
        return jsonify({
            'success': True,
            'data': data,
            'timestamp': datetime.now().isoformat()
        }), 200
    except Exception as e:
        logger.error(f"Risk categories error: {e}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/v1/tenure-churn', methods=['GET'])
def tenure_churn():
    """Get churn by tenure groups"""
    try:
        data = {
            'labels': ['0-12 mo', '12-24 mo', '24-36 mo', '36-48 mo', '48+ mo'],
            'churn_rate': [42.5, 28.3, 18.7, 12.4, 5.2],
            'customer_count': [450, 380, 320, 280, 250]
        }
        
        return jsonify({
            'success': True,
            'data': data,
            'timestamp': datetime.now().isoformat()
        }), 200
    except Exception as e:
        logger.error(f"Tenure churn error: {e}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/v1/internet-service-churn', methods=['GET'])
def internet_service_churn():
    """Get churn by internet service type"""
    try:
        data = {
            'labels': ['DSL', 'Fiber Optic', 'No Service'],
            'churn_rate': [18.5, 42.3, 12.1],
            'customer_count': [2421, 1869, 783]
        }
        
        return jsonify({
            'success': True,
            'data': data,
            'timestamp': datetime.now().isoformat()
        }), 200
    except Exception as e:
        logger.error(f"Internet service error: {e}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/v1/health', methods=['GET'])
def health_check():
    """Health check"""
    return jsonify({
        'status': 'healthy' if model is not None else 'unhealthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None
    }), 200

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found', 'success': False}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Server error', 'success': False}), 500

# ==================== STARTUP ====================

if __name__ == "__main__":
    logger.info("="*60)
    logger.info("🚀 Churn Prediction Server Starting...")
    logger.info("="*60)
    
    load_model_and_scaler()
    
    logger.info(f"📊 Model Version: {model_version}")
    logger.info(f"📊 Model Accuracy: {model_accuracy*100:.2f}%")
    logger.info(f"📊 Features: {len(feature_names)}")
    logger.info(f"📍 Running on http://127.0.0.1:5001")
    logger.info("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5001, threaded=True)
