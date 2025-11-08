import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Hospital Readmission Risk Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff6b6b;
    }
    .stMetric > div > div > div > div {
        font-size: 2rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def generate_sample_data(n_samples=1000):
    """Generate realistic sample hospital data"""
    np.random.seed(42)
    
    # Patient demographics
    ages = np.random.normal(65, 15, n_samples).clip(18, 95)
    genders = np.random.choice(['Male', 'Female'], n_samples)
    
    # Medical conditions
    diabetes = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    hypertension = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    heart_disease = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    
    # Hospital stay details
    los = np.random.exponential(5, n_samples).clip(1, 30)  # Length of stay
    num_procedures = np.random.poisson(2, n_samples)
    num_medications = np.random.poisson(5, n_samples)
    
    # Admission types
    admission_types = np.random.choice(['Emergency', 'Elective', 'Urgent'], n_samples, p=[0.5, 0.3, 0.2])
    
    # Create readmission risk based on features (higher risk factors)
    risk_score = (
        (ages > 70) * 0.3 +
        diabetes * 0.2 +
        hypertension * 0.15 +
        heart_disease * 0.25 +
        (los > 7) * 0.2 +
        (num_procedures > 3) * 0.1 +
        (admission_types == 'Emergency') * 0.15
    )
    
    # Add some noise and create binary readmission outcome
    risk_score += np.random.normal(0, 0.1, n_samples)
    readmitted = (risk_score + np.random.normal(0, 0.2, n_samples) > 0.4).astype(int)
    
    data = pd.DataFrame({
        'patient_id': range(1, n_samples + 1),
        'age': ages.round().astype(int),
        'gender': genders,
        'diabetes': diabetes,
        'hypertension': hypertension,
        'heart_disease': heart_disease,
        'length_of_stay': los.round(1),
        'num_procedures': num_procedures,
        'num_medications': num_medications,
        'admission_type': admission_types,
        'readmitted_30_days': readmitted,
        'risk_score': risk_score.round(3)
    })
    
    return data

@st.cache_data
def train_model(data):
    """Train machine learning model for readmission prediction"""
    # Prepare features
    features = data.copy()
    le_gender = LabelEncoder()
    le_admission = LabelEncoder()
    
    features['gender_encoded'] = le_gender.fit_transform(features['gender'])
    features['admission_type_encoded'] = le_admission.fit_transform(features['admission_type'])
    
    # Select features for training
    X = features[['age', 'gender_encoded', 'diabetes', 'hypertension', 'heart_disease', 
                  'length_of_stay', 'num_procedures', 'num_medications', 'admission_type_encoded']]
    y = features['readmitted_30_days']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, accuracy, X_test, y_test, y_pred, le_gender, le_admission

def main():
    st.title("🏥 Hospital Patient Readmission Risk Prediction Dashboard")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("Dashboard Controls")
    
    # Generate or load data
    if st.sidebar.button("Generate New Sample Data"):
        st.cache_data.clear()
    
    data = generate_sample_data()
    
    # Train model
    model, accuracy, X_test, y_test, y_pred, le_gender, le_admission = train_model(data)
    
    # Main dashboard
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Patients", len(data))
    
    with col2:
        readmission_rate = (data['readmitted_30_days'].sum() / len(data) * 100)
        st.metric("Readmission Rate", f"{readmission_rate:.1f}%")
    
    with col3:
        avg_los = data['length_of_stay'].mean()
        st.metric("Avg Length of Stay", f"{avg_los:.1f} days")
    
    with col4:
        st.metric("Model Accuracy", f"{accuracy:.1%}")
    
    st.markdown("---")
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🔮 Risk Prediction", "📈 Analytics", "🧠 Model Performance"])
    
    with tab1:
        st.header("Patient Data Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Age distribution
            fig_age = px.histogram(data, x='age', nbins=20, title='Age Distribution',
                                 color_discrete_sequence=['#ff6b6b'])
            st.plotly_chart(fig_age, use_container_width=True)
            
            # Gender distribution
            gender_counts = data['gender'].value_counts()
            fig_gender = px.pie(values=gender_counts.values, names=gender_counts.index,
                              title='Gender Distribution')
            st.plotly_chart(fig_gender, use_container_width=True)
        
        with col2:
            # Readmission by admission type
            readmit_admission = data.groupby('admission_type')['readmitted_30_days'].mean().reset_index()
            fig_admission = px.bar(readmit_admission, x='admission_type', y='readmitted_30_days',
                                 title='Readmission Rate by Admission Type',
                                 color='readmitted_30_days', color_continuous_scale='Reds')
            st.plotly_chart(fig_admission, use_container_width=True)
            
            # Length of stay vs readmission
            fig_los = px.box(data, x='readmitted_30_days', y='length_of_stay',
                           title='Length of Stay vs Readmission',
                           labels={'readmitted_30_days': 'Readmitted (0=No, 1=Yes)'})
            st.plotly_chart(fig_los, use_container_width=True)
        
        # Data table
        st.subheader("Sample Patient Data")
        st.dataframe(data.head(100), use_container_width=True)
    
    with tab2:
        st.header("Individual Patient Risk Prediction")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Patient Information")
            
            # Input fields for prediction
            age = st.slider("Age", 18, 95, 65)
            gender = st.selectbox("Gender", ['Male', 'Female'])
            diabetes = st.checkbox("Diabetes")
            hypertension = st.checkbox("Hypertension")
            heart_disease = st.checkbox("Heart Disease")
            length_of_stay = st.slider("Length of Stay (days)", 1.0, 30.0, 5.0)
            num_procedures = st.slider("Number of Procedures", 0, 10, 2)
            num_medications = st.slider("Number of Medications", 0, 20, 5)
            admission_type = st.selectbox("Admission Type", ['Emergency', 'Elective', 'Urgent'])
            
            if st.button("Predict Readmission Risk"):
                # Prepare input data
                gender_encoded = le_gender.transform([gender])[0]
                admission_encoded = le_admission.transform([admission_type])[0]
                
                input_data = np.array([[age, gender_encoded, int(diabetes), int(hypertension),
                                      int(heart_disease), length_of_stay, num_procedures,
                                      num_medications, admission_encoded]])
                
                # Make prediction
                prediction = model.predict(input_data)[0]
                probability = model.predict_proba(input_data)[0][1]
                
                # Display results
                st.subheader("Prediction Results")
                
                risk_level = "High" if probability > 0.6 else "Medium" if probability > 0.3 else "Low"
                risk_color = "red" if risk_level == "High" else "orange" if risk_level == "Medium" else "green"
                
                st.markdown(f"**Risk Level:** <span style='color: {risk_color}'>{risk_level}</span>", 
                           unsafe_allow_html=True)
                st.metric("Readmission Probability", f"{probability:.1%}")
                st.metric("Prediction", "Will be readmitted" if prediction == 1 else "Will not be readmitted")
        
        with col2:
            # Risk factors visualization
            st.subheader("Risk Factors Analysis")
            
            # Feature importance
            feature_names = ['Age', 'Gender', 'Diabetes', 'Hypertension', 'Heart Disease',
                           'Length of Stay', 'Procedures', 'Medications', 'Admission Type']
            importance = model.feature_importances_
            
            fig_importance = px.bar(x=importance, y=feature_names, orientation='h',
                                  title='Feature Importance in Prediction Model',
                                  labels={'x': 'Importance', 'y': 'Features'})
            fig_importance.update_layout(height=400)
            st.plotly_chart(fig_importance, use_container_width=True)
            
            # Risk distribution
            risk_dist = data['risk_score'].copy()
            fig_risk = px.histogram(risk_dist, nbins=30, title='Risk Score Distribution',
                                  color_discrete_sequence=['#ff6b6b'])
            st.plotly_chart(fig_risk, use_container_width=True)
    
    with tab3:
        st.header("Advanced Analytics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Correlation heatmap
            st.subheader("Feature Correlations")
            corr_data = data[['age', 'diabetes', 'hypertension', 'heart_disease',
                            'length_of_stay', 'num_procedures', 'num_medications',
                            'readmitted_30_days']].corr()
            
            fig_heatmap = px.imshow(corr_data, text_auto=True, aspect="auto",
                                  title="Correlation Matrix")
            st.plotly_chart(fig_heatmap, use_container_width=True)
            
            # Age vs readmission
            age_groups = pd.cut(data['age'], bins=[0, 40, 60, 80, 100], labels=['<40', '40-60', '60-80', '80+'])
            age_readmit = data.groupby(age_groups)['readmitted_30_days'].mean().reset_index()
            
            fig_age_readmit = px.bar(age_readmit, x='age', y='readmitted_30_days',
                                   title='Readmission Rate by Age Group')
            st.plotly_chart(fig_age_readmit, use_container_width=True)
        
        with col2:
            # Comorbidity analysis
            st.subheader("Comorbidity Impact")
            
            # Multiple conditions
            data['comorbidity_count'] = data['diabetes'] + data['hypertension'] + data['heart_disease']
            comorbidity_readmit = data.groupby('comorbidity_count')['readmitted_30_days'].mean().reset_index()
            
            fig_comorbidity = px.line(comorbidity_readmit, x='comorbidity_count', y='readmitted_30_days',
                                    title='Readmission Rate by Number of Comorbidities',
                                    markers=True)
            st.plotly_chart(fig_comorbidity, use_container_width=True)
            
            # Procedures vs medications
            fig_scatter = px.scatter(data, x='num_procedures', y='num_medications',
                                   color='readmitted_30_days', size='length_of_stay',
                                   title='Procedures vs Medications (sized by LOS)',
                                   color_continuous_scale='Reds')
            st.plotly_chart(fig_scatter, use_container_width=True)
    
    with tab4:
        st.header("Model Performance Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = px.imshow(cm, text_auto=True, aspect="auto",
                             title="Confusion Matrix",
                             labels=dict(x="Predicted", y="Actual"),
                             x=['Not Readmitted', 'Readmitted'],
                             y=['Not Readmitted', 'Readmitted'])
            st.plotly_chart(fig_cm, use_container_width=True)
            
            # Classification Report
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.round(3))
        
        with col2:
            # ROC-like visualization (simplified)
            probabilities = model.predict_proba(X_test)[:, 1]
            
            # Probability distribution
            fig_prob = px.histogram(x=probabilities, nbins=20,
                                  title='Predicted Probability Distribution',
                                  labels={'x': 'Predicted Probability'})
            st.plotly_chart(fig_prob, use_container_width=True)
            
            # Model metrics
            st.subheader("Model Metrics")
            st.metric("Accuracy", f"{accuracy:.1%}")
            st.metric("Precision", f"{report['1']['precision']:.1%}")
            st.metric("Recall", f"{report['1']['recall']:.1%}")
            st.metric("F1-Score", f"{report['1']['f1-score']:.1%}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Hospital Readmission Risk Prediction Dashboard | Built with Streamlit & Machine Learning</p>
        <p>⚠️ This is a demonstration tool with synthetic data. Not for actual medical decisions.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()