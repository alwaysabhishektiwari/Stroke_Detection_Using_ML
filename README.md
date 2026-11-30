🫀 Heart Disease Prediction System
A machine learning web application that estimates the likelihood of
heart disease from selected clinical measurements. The application is
built with Python, Streamlit, Pandas, and a pre-trained
K-Nearest Neighbors (KNN) classifier.
Live application:
https://abhishek-tiwari-1-strokedetection.streamlit.app/

Project Overview
This project provides a simple interactive interface where a user enters
clinical information and receives a machine-learning prediction. The
deployed application currently uses a KNN model and a pre-fitted scaler
to process the input before prediction.

Important project-scope clarification: Although the deployed URL
contains the words stroke-detection, the source code and heart.csv
dataset supplied with this project implement heart disease
prediction, not stroke prediction. The target column is
HeartDisease. Do not describe this implementation as a stroke
prediction model unless it is rebuilt using an appropriate stroke
dataset and target variable.
Features
- Interactive Streamlit interface.
- Patient input fields for age, sex, chest pain type, resting blood
  pressure, cholesterol, fasting blood sugar, resting ECG, maximum
  heart rate, exercise-induced angina, Oldpeak, and ST slope.
- One-hot input-column alignment using the saved expected feature
  columns.
- Feature scaling using the saved scaler.
- Prediction using a pre-trained KNN classifier.
- Result message indicating the model's predicted class.
- Educational-use medical disclaimer.
Machine Learning Workflow
1. Input collection: The application collects the clinical
   attributes through Streamlit controls.
2. Input preparation: Categorical values are represented using the
   feature columns expected by the trained model.
3. Feature alignment: Missing expected columns are added with a
   value of 0, and columns are arranged in the saved training order.
4. Feature scaling: The prepared input is transformed using
   heart_scaler.pkl.
5. Prediction: The scaled input is passed to knn_heart_model.pkl.
6. Result display: The application displays the predicted class as
   either a higher or lower likelihood of heart disease.
The application currently calls model.predict(); it does not display a
calibrated medical risk score or prediction probability.
Dataset
The supplied heart.csv file contains 918 records and 12
columns:

  Column             Description
  Age              Age in years
Sex              Sex category (M or F)
ChestPainType    Chest pain category
RestingBP        Resting blood pressure
Cholesterol      Cholesterol measurement
FastingBS        Fasting blood sugar indicator
RestingECG       Resting electrocardiogram category
MaxHR            Maximum heart rate
ExerciseAngina   Exercise-induced angina indicator
Oldpeak          ST depression measurement
ST_Slope         ST slope category
HeartDisease     Target label (0 or 1)

The supplied dataset contains 508 records with target value 1 and 410
records with target value 0.
Technology Stack
- Language: Python
- Web application: Streamlit
- Data handling: Pandas, NumPy
- Machine learning: Scikit-learn (KNN classifier and
  preprocessing)
- Model persistence: Joblib
- Dataset format: CSV
Project Structure
Stroke_Detection_Using_ML/
│
├── app.py
├── heart.csv
├── HeartdiseaseFinal.ipynb
├── knn_heart_model.pkl
├── heart_scaler.pkl
├── heart_columns.pkl
├── requirements.txt
├── README.md
└── Screenshot .png
Important Files
- app.py --- Streamlit application and prediction workflow.
- heart.csv --- Dataset used by the project.
- HeartdiseaseFinal.ipynb --- Jupyter Notebook for the
  model-development work.
- knn_heart_model.pkl --- Saved KNN model.
- heart_scaler.pkl --- Saved feature scaler.
- heart_columns.pkl --- Saved expected input feature-column order.
- requirements.txt --- Python dependencies.
Run the Project Locally
1. Clone the repository
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Stroke_Detection_Using_ML
Replace <YOUR_GITHUB_REPOSITORY_URL> with your actual repository URL.
2. Create and activate a virtual environment
Windows:
python -m venv venv
venv\Scripts\activate
macOS / Linux:
python3 -m venv venv
source venv/bin/activate
3. Install dependencies
pip install -r requirements.txt
4. Run the Streamlit application
streamlit run app.py
The application will open in your browser, usually at:
http://localhost:8501
Deployment
The application is deployed using Streamlit Community Cloud:

Live Demo: https://abhishek-tiwari-1-strokedetection.streamlit.app/

To deploy your own copy, push the project files to a GitHub repository
and configure the Streamlit app to use app.py as its entry point.
Ensure that the model files and requirements.txt are included in the
repository.
Current Limitations
- The current implementation uses one saved KNN classifier.
- The application displays a predicted class, not a calibrated
  probability.
- The application does not currently include SHAP explanations,
  patient-history storage, PDF report generation, or a
  model-comparison dashboard.
- Model performance and clinical validity must be established through
  appropriate evaluation; they should not be inferred from the
  existence of a deployed application.
Future Enhancements
Potential future improvements include:
- Compare KNN with Logistic Regression, Decision Tree, Random Forest,
  and Support Vector Machine models.
- Add stratified cross-validation and evaluation metrics such as
  precision, recall, F1-score, and ROC-AUC.
- Add confusion-matrix and ROC-curve visualizations.
- Add explainable AI using SHAP, with clear explanations of model
  behaviour.
- Add prediction-history functionality with privacy-conscious data
  handling.
- Generate downloadable PDF prediction summaries.
- Improve input validation, error handling, and application testing.
These are proposed enhancements and are not represented as existing
features.
Disclaimer
This application is developed for educational and demonstration
purposes only. It is not a medical device and must not be used for
diagnosis, treatment decisions, or emergency assessment. Its output is a
machine-learning prediction based on the supplied data and is not a
substitute for advice from a qualified healthcare professional. Anyone
with health concerns should consult an appropriately qualified
clinician.
Author
Abhishek Tiwari

Developed as an academic machine learning project.
