from flask import Flask, render_template, request, jsonify
from model import WineCultivarModel
import os

app = Flask(__name__)

# Initialize the model
wine_model = WineCultivarModel()

# Load the trained model (or train if not exists)
if not wine_model.load_model():
    print("No trained model found. Training new model...")
    from model import train_and_save_model

    train_and_save_model()
    wine_model.load_model()


@app.route('/')
def home():
    """Render the main page"""
    return render_template('index.html', feature_names=wine_model.feature_names)


@app.route('/predict', methods=['POST'])
def predict():
    """Handle wine cultivar prediction requests"""
    try:
        # Get JSON data from request
        data = request.get_json()

        # Extract features (expecting all 13 features)
        features = {}

        # Validate that we have all required features
        for feature_name in wine_model.feature_names:
            if feature_name not in data:
                return jsonify({
                    'success': False,
                    'error': f'Missing feature: {feature_name}'
                })

            try:
                features[feature_name] = float(data[feature_name])
            except (ValueError, TypeError):
                return jsonify({
                    'success': False,
                    'error': f'Invalid value for feature: {feature_name}'
                })

            # Basic validation (features should be positive for wine data)
            if features[feature_name] < 0:
                return jsonify({
                    'success': False,
                    'error': f'{feature_name} must be a positive number'
                })

        # Make prediction
        prediction, probabilities = wine_model.predict(features)

        # prediction: 0, 1, or 2 (cultivar class)
        # probabilities: array of probabilities for each class

        cultivar_number = int(prediction) + 1  # Convert 0,1,2 to 1,2,3
        confidence = float(probabilities[prediction]) * 100

        # Return result
        return jsonify({
            'success': True,
            'cultivar': cultivar_number,
            'cultivar_name': f'Cultivar {cultivar_number}',
            'confidence': round(confidence, 1),
            'probabilities': {
                'cultivar_1': round(float(probabilities[0]) * 100, 1),
                'cultivar_2': round(float(probabilities[1]) * 100, 1),
                'cultivar_3': round(float(probabilities[2]) * 100, 1)
            },
            'message': f'🍷 This wine is from Cultivar {cultivar_number}'
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })


@app.route('/sample-data')
def sample_data():
    """Provide sample data for testing"""
    try:
        # Load samples from the dataset
        import pandas as pd
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = os.path.join(base_dir, 'data', 'wine.csv')

        df = pd.read_csv(data_path)

        # Get one sample from each cultivar
        samples = {}
        for cultivar in [0, 1, 2]:
            sample = df[df['cultivar'] == cultivar].iloc[0].drop('cultivar').to_dict()
            samples[f'cultivar_{cultivar + 1}'] = sample

        return jsonify({
            'success': True,
            'samples': samples
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })


if __name__ == '__main__':
    # For local development
    app.run(debug=True, host='0.0.0.0', port=5000)