import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Hospital Readmission Risk & AI Recommendations",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clinical Knowledge Base for RAG
CLINICAL_KNOWLEDGE = {
    "low_sodium": {
        "condition": "Hyponatremia (Low Sodium)",
        "guidelines": "Follow American Heart Association guidelines for fluid restriction",
        "medications": ["Furosemide", "Hypertonic saline (3%)"],
        "specialist": "Nephrology/Cardiology",
        "followup": 7
    },
    "frequent_admissions": {
        "condition": "Frequent Hospital Admissions",
        "guidelines": "Implement transitional care and care coordination per CMS guidelines",
        "medications": ["ACE inhibitors", "Beta-blockers"],
        "specialist": "Case Manager/Social Work",
        "followup": 3
    },
    "medication_changes": {
        "condition": "Recent Medication Changes",
        "guidelines": "Medication reconciliation per ISMP standards",
        "medications": ["Warfarin", "Metoprolol", "Lisinopril"],
        "specialist": "Pharmacist",
        "followup": 5
    },
    "high_age": {
        "condition": "Advanced Age (>70 years)",
        "guidelines": "Geriatric assessment and fall risk evaluation",
        "medications": ["Avoid benzodiazepines", "Review polypharmacy"],
        "specialist": "Geriatrics",
        "followup": 14
    },
    "diabetes": {
        "condition": "Diabetes Mellitus",
        "guidelines": "HbA1c monitoring and glycemic control per ADA standards",
        "medications": ["Metformin", "Empagliflozin", "GLP-1 agonists"],
        "specialist": "Endocrinology",
        "followup": 10
    },
    "heart_disease": {
        "condition": "Cardiovascular Disease",
        "guidelines": "LVEF assessment, arrhythmia screening, heart failure management",
        "medications": ["Lisinopril", "Carvedilol", "Spironolactone"],
        "specialist": "Cardiology",
        "followup": 7
    }
}

@st.cache_data
def generate_sample_data(n_samples=1000):
    np.random.seed(42)
    
    ages = np.random.normal(65, 15, n_samples).clip(18, 95)
    genders = np.random.choice(['Male', 'Female'], n_samples)
    
    diabetes = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    hypertension = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    heart_disease = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    
    los = np.random.exponential(5, n_samples).clip(1, 30)
    num_procedures = np.random.poisson(2, n_samples)
    num_medications = np.random.poisson(5, n_samples)
    
    admission_types = np.random.choice(['Emergency', 'Elective', 'Urgent'], n_samples, p=[0.5, 0.3, 0.2])
    
    risk_score = (
        (ages > 70) * 0.3 +
        diabetes * 0.2 +
        hypertension * 0.15 +
        heart_disease * 0.25 +
        (los > 7) * 0.2 +
        (num_procedures > 3) * 0.1 +
        (admission_types == 'Emergency') * 0.15
    )
    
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
    features = data.copy()
    le_gender = LabelEncoder()
    le_admission = LabelEncoder()
    
    features['gender_encoded'] = le_gender.fit_transform(features['gender'])
    features['admission_type_encoded'] = le_admission.fit_transform(features['admission_type'])
    
    X = features[['age', 'gender_encoded', 'diabetes', 'hypertension', 'heart_disease', 
                  'length_of_stay', 'num_procedures', 'num_medications', 'admission_type_encoded']]
    y = features['readmitted_30_days']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, accuracy, X_test, y_test, y_pred, le_gender, le_admission

def generate_clinical_report(patient_data, probability, risk_level, gender):
    """Generate AI-powered clinical recommendations using RAG principles"""
    
    report = []
    report.append("=" * 60)
    report.append("CLINICAL READMISSION RISK REPORT")
    report.append("=" * 60)
    report.append(f"\n📋 Patient Demographics:")
    report.append(f"  • Gender: {gender}")
    report.append(f"  • Age: {patient_data['age']} years")
    report.append(f"  • Admission Type: {patient_data['admission_type']}")
    
    report.append(f"\n⚠️ READMISSION RISK ASSESSMENT:")
    report.append(f"  • Risk Level: {risk_level}")
    report.append(f"  • Probability: {probability:.1%}")
    report.append(f"  • Length of Stay: {patient_data['length_of_stay']} days")
    
    # Identify key drivers
    report.append(f"\n🔍 KEY RISK DRIVERS:")
    risk_drivers = []
    
    if patient_data['age'] > 70:
        risk_drivers.append("Advanced age (>70 years)")
    if patient_data['diabetes']:
        risk_drivers.append("Diabetes mellitus")
    if patient_data['heart_disease']:
        risk_drivers.append("Cardiovascular disease")
    if patient_data['hypertension']:
        risk_drivers.append("Hypertension")
    if patient_data['num_procedures'] > 3:
        risk_drivers.append(f"Multiple procedures ({patient_data['num_procedures']})")
    if patient_data['length_of_stay'] > 7:
        risk_drivers.append("Prolonged hospital stay (>7 days)")
    if patient_data['admission_type'] == 'Emergency':
        risk_drivers.append("Emergency admission")
    
    for i, driver in enumerate(risk_drivers, 1):
        report.append(f"  {i}. {driver}")
    
    # Gender-specific insights
    report.append(f"\n👥 GENDER-SPECIFIC INSIGHTS ({gender}):")
    if gender == "Female":
        report.append("  • Higher risk of post-discharge depression")
        report.append("  • Consider screening for social determinants")
        report.append("  • Evaluate for medication adherence barriers")
    else:
        report.append("  • Higher baseline cardiovascular risk")
        report.append("  • Monitor for behavioral health factors")
        report.append("  • Assess occupational stress levels")
    
    # Clinical recommendations
    report.append(f"\n💊 MEDICATION RECOMMENDATIONS:")
    recommended_meds = set()
    specialists = set()
    max_followup = 0
    
    for driver_type, knowledge in CLINICAL_KNOWLEDGE.items():
        if driver_type == "high_age" and patient_data['age'] > 70:
            recommended_meds.update(knowledge['medications'])
            specialists.add(knowledge['specialist'])
            max_followup = max(max_followup, knowledge['followup'])
        elif driver_type == "diabetes" and patient_data['diabetes']:
            recommended_meds.update(knowledge['medications'])
            specialists.add(knowledge['specialist'])
            max_followup = max(max_followup, knowledge['followup'])
        elif driver_type == "heart_disease" and patient_data['heart_disease']:
            recommended_meds.update(knowledge['medications'])
            specialists.add(knowledge['specialist'])
            max_followup = max(max_followup, knowledge['followup'])
    
    for i, med in enumerate(list(recommended_meds)[:5], 1):
        report.append(f"  {i}. {med}")
    
    # Specialist referrals
    report.append(f"\n👨‍⚕️ RECOMMENDED SPECIALIST CONSULTATIONS:")
    for i, specialist in enumerate(specialists, 1):
        report.append(f"  {i}. {specialist}")
    
    # Action plan
    report.append(f"\n📅 DISCHARGE ACTION PLAN:")
    report.append(f"  • Schedule follow-up appointment: Within {max_followup} days")
    report.append(f"  • Medication reconciliation: Within 48 hours")
    report.append(f"  • Patient education session: Before discharge")
    report.append(f"  • Arrange transportation if needed")
    
    # Evidence-based guidance
    report.append(f"\n📚 CLINICAL GUIDELINES REFERENCED:")
    report.append(f"  • American Heart Association (AHA) Standards")
    report.append(f"  • American Diabetes Association (ADA) Guidelines")
    report.append(f"  • CMS Transitional Care Models")
    report.append(f"  • ISMP Medication Safety Standards")
    
    report.append(f"\n⚠️ DISCLAIMER:")
    report.append(f"  This is an AI-assisted recommendation tool.")
    report.append(f"  Clinical judgment by healthcare providers is required.")
    
    report.append("=" * 60)
    
    return "\n".join(report)

def main():
    st.title("🏥 Hospital Readmission Risk & AI Recommendations")
    st.markdown("*AI-Powered Clinical Decision Support System*")
    st.markdown("---")
    
    st.sidebar.header("⚙️ Dashboard Controls")
    
    if st.sidebar.button("🔄 Generate New Sample Data"):
        st.cache_data.clear()
    
    data = generate_sample_data()
    model, accuracy, X_test, y_test, y_pred, le_gender, le_admission = train_model(data)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("👥 Total Patients", len(data))
    
    with col2:
        readmission_rate = (data['readmitted_30_days'].sum() / len(data) * 100)
        st.metric("📊 Readmission Rate", f"{readmission_rate:.1f}%")
    
    with col3:
        avg_los = data['length_of_stay'].mean()
        st.metric("🛏️ Avg LOS", f"{avg_los:.1f} days")
    
    with col4:
        st.metric("🤖 Model Accuracy", f"{accuracy:.1%}")
    
    st.markdown("---")
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Data Overview", "🔮 Risk Prediction & AI Report", "📈 Analytics", "🧠 Model Performance", "📋 Clinical Insights"])
    
    with tab1:
        st.header("Patient Data Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_age = px.histogram(data, x='age', nbins=20, title='Age Distribution',
                                 color_discrete_sequence=['#ff6b6b'])
            st.plotly_chart(fig_age, use_container_width=True)
            
            gender_counts = data['gender'].value_counts()
            fig_gender = px.pie(values=gender_counts.values, names=gender_counts.index,
                              title='Gender Distribution')
            st.plotly_chart(fig_gender, use_container_width=True)
        
        with col2:
            readmit_admission = data.groupby('admission_type')['readmitted_30_days'].mean().reset_index()
            fig_admission = px.bar(readmit_admission, x='admission_type', y='readmitted_30_days',
                                 title='Readmission Rate by Admission Type',
                                 color='readmitted_30_days', color_continuous_scale='Reds')
            st.plotly_chart(fig_admission, use_container_width=True)
            
            fig_los = px.box(data, x='readmitted_30_days', y='length_of_stay',
                           title='Length of Stay vs Readmission',
                           labels={'readmitted_30_days': 'Readmitted (0=No, 1=Yes)'})
            st.plotly_chart(fig_los, use_container_width=True)
        
        st.subheader("Sample Patient Data")
        st.dataframe(data.head(100), use_container_width=True)
    
    with tab2:
        st.header("Individual Patient Risk Prediction & AI Recommendations")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Patient Information")
            
            age = st.slider("Age", 18, 95, 65)
            gender = st.selectbox("Gender", ['Male', 'Female'])
            diabetes = st.checkbox("Diabetes")
            hypertension = st.checkbox("Hypertension")
            heart_disease = st.checkbox("Heart Disease")
            length_of_stay = st.slider("Length of Stay (days)", 1.0, 30.0, 5.0)
            num_procedures = st.slider("Number of Procedures", 0, 10, 2)
            num_medications = st.slider("Number of Medications", 0, 20, 5)
            admission_type = st.selectbox("Admission Type", ['Emergency', 'Elective', 'Urgent'])
            
            if st.button("🔮 Predict & Generate AI Report"):
                gender_encoded = le_gender.transform([gender])[0]
                admission_encoded = le_admission.transform([admission_type])[0]
                
                input_data = np.array([[age, gender_encoded, int(diabetes), int(hypertension),
                                      int(heart_disease), length_of_stay, num_procedures,
                                      num_medications, admission_encoded]])
                
                prediction = model.predict(input_data)[0]
                probability = model.predict_proba(input_data)[0][1]
                
                risk_level = "🔴 HIGH" if probability > 0.6 else "🟠 MEDIUM" if probability > 0.3 else "🟢 LOW"
                
                patient_info = {
                    'age': age,
                    'gender': gender,
                    'diabetes': diabetes,
                    'hypertension': hypertension,
                    'heart_disease': heart_disease,
                    'length_of_stay': length_of_stay,
                    'num_procedures': num_procedures,
                    'num_medications': num_medications,
                    'admission_type': admission_type
                }
                
                st.subheader("Prediction Results")
                st.metric("Risk Level", risk_level)
                st.metric("Readmission Probability", f"{probability:.1%}")
                
        with col2:
            st.subheader("Feature Importance")
            
            feature_names = ['Age', 'Gender', 'Diabetes', 'Hypertension', 'Heart Disease',
                           'Length of Stay', 'Procedures', 'Medications', 'Admission Type']
            importance = model.feature_importances_
            
            fig_importance = px.bar(x=importance, y=feature_names, orientation='h',
                                  title='Feature Importance in Prediction',
                                  labels={'x': 'Importance', 'y': 'Features'})
            fig_importance.update_layout(height=400)
            st.plotly_chart(fig_importance, use_container_width=True)
        
        # Display Clinical Report
        if 'patient_info' in locals():
            st.markdown("---")
            st.subheader("📋 AI-Generated Clinical Report")
            
            clinical_report = generate_clinical_report(patient_info, probability, risk_level, gender)
            st.text(clinical_report)
            
            # Download report
            st.download_button(
                label="📥 Download Clinical Report",
                data=clinical_report,
                file_name=f"clinical_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
    
    with tab3:
        st.header("Advanced Analytics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Gender-Based Readmission Analysis")
            gender_readmit = data.groupby('gender')['readmitted_30_days'].agg(['sum', 'count', 'mean']).reset_index()
            gender_readmit.columns = ['Gender', 'Readmitted', 'Total', 'Rate']
            
            fig_gender_readmit = px.bar(gender_readmit, x='Gender', y='Rate',
                                       title='Readmission Rate by Gender',
                                       color='Gender', color_discrete_map={'Male': '#3498db', 'Female': '#e74c3c'})
            st.plotly_chart(fig_gender_readmit, use_container_width=True)
            st.dataframe(gender_readmit, use_container_width=True)
        
        with col2:
            st.subheader("Age Group Analysis")
            age_groups = pd.cut(data['age'], bins=[0, 40, 60, 80, 100], labels=['<40', '40-60', '60-80', '80+'])
            age_readmit = data.groupby(age_groups)['readmitted_30_days'].mean().reset_index()
            
            fig_age_readmit = px.bar(age_readmit, x='age', y='readmitted_30_days',
                                   title='Readmission Rate by Age Group')
            st.plotly_chart(fig_age_readmit, use_container_width=True)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Comorbidity Impact")
            data['comorbidity_count'] = data['diabetes'] + data['hypertension'] + data['heart_disease']
            comorbidity_readmit = data.groupby('comorbidity_count')['readmitted_30_days'].mean().reset_index()
            
            fig_comorbidity = px.line(comorbidity_readmit, x='comorbidity_count', y='readmitted_30_days',
                                    title='Readmission by Number of Comorbidities',
                                    markers=True)
            st.plotly_chart(fig_comorbidity, use_container_width=True)
        
        with col2:
            st.subheader("Correlation Matrix")
            corr_data = data[['age', 'diabetes', 'hypertension', 'heart_disease',
                            'length_of_stay', 'num_procedures', 'readmitted_30_days']].corr()
            
            fig_heatmap = px.imshow(corr_data, text_auto=True, aspect="auto",
                                  title="Feature Correlations")
            st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with tab4:
        st.header("Model Performance Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = px.imshow(cm, text_auto=True, aspect="auto",
                             title="Confusion Matrix",
                             labels=dict(x="Predicted", y="Actual"),
                             x=['Not Readmitted', 'Readmitted'],
                             y=['Not Readmitted', 'Readmitted'])
            st.plotly_chart(fig_cm, use_container_width=True)
            
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.round(3))
        
        with col2:
            probabilities = model.predict_proba(X_test)[:, 1]
            
            fig_prob = px.histogram(x=probabilities, nbins=20,
                                  title='Predicted Probability Distribution',
                                  labels={'x': 'Predicted Probability'})
            st.plotly_chart(fig_prob, use_container_width=True)
            
            st.subheader("Model Metrics Summary")
            st.metric("Accuracy", f"{accuracy:.1%}")
            st.metric("Precision", f"{report['1']['precision']:.1%}")
            st.metric("Recall", f"{report['1']['recall']:.1%}")
            st.metric("F1-Score", f"{report['1']['f1-score']:.1%}")
    
    with tab5:
        st.header("📋 Clinical Insights & Guidelines")
        
        st.subheader("Clinical Knowledge Base (RAG)")
        
        for key, value in CLINICAL_KNOWLEDGE.items():
            with st.expander(f"📌 {value['condition']}"):
                st.write(f"**Guidelines:** {value['guidelines']}")
                st.write(f"**Key Medications:** {', '.join(value['medications'])}")
                st.write(f"**Recommended Specialist:** {value['specialist']}")
                st.write(f"**Follow-up Timeline:** {value['followup']} days")
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🏥 Hospital Readmission Risk & AI Recommendations | Built with Streamlit & ML</p>
        <p>⚠️ Demonstration tool with synthetic data. Not for actual medical decisions.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()