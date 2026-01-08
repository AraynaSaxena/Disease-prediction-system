from flask import Flask, request, jsonify, render_template
import pickle

# Load necessary files
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
descriptions = pickle.load(open("disease_descriptions.pkl", "rb"))
precautions = pickle.load(open("disease_precautions.pkl", "rb"))

# Initialize Flask app
app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get symptoms from user input
        symptoms = request.json.get("symptoms", "")

        if not symptoms:
            return jsonify({"error": "No symptoms provided"}), 400

        # Transform symptoms using the vectorizer
        symptom_vector = vectorizer.transform([symptoms])

        # Predict disease probabilities
        probabilities = model.decision_function(symptom_vector)
        sorted_indices = probabilities.argsort()[0][::-1][:5]  # Top 5 indices
        top_diseases = model.classes_[sorted_indices]

        results = []
        for disease in top_diseases:
            description = descriptions.loc[disease, 'Description'] if disease in descriptions.index else "No description available."
            precaution_list = precautions.loc[disease, 'precautions'] if disease in precautions.index else "No precautions available."
            results.append({
                "disease": disease,
                "description": description,
                "precautions": precaution_list
            })

        return jsonify({"predictions": results})

    except Exception as e:
        return jsonify({"error": f"An error occurred during prediction: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True)
