import streamlit as st
import pandas as pd
import joblib
import numpy as np
import lightgbm as lgb

# Page configuration
st.set_page_config(
    page_title="Employee Performance Predictor",
    page_icon="🎯",
    layout="wide"
)

# Title
st.title("🎯 Employee Performance Predictor")
st.write("Predict employee performance using machine learning")

@st.cache_resource
def load_model_artifacts():
    """Load all model artifacts"""
    try:
        model = joblib.load('employee_performance_model.pkl')
        scaler = joblib.load('scaler.pkl')
        feature_names = scaler.feature_names_in_
        feature_defaults = joblib.load('feature_defaults.pkl')
        onehot_encoder = joblib.load('onehot_encoder.pkl')
        target_encoding_maps = joblib.load('target_encoding_maps.pkl')
        return model, scaler, feature_names, feature_defaults, onehot_encoder, target_encoding_maps
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None, None, None

def preprocess_input_v2(input_data, onehot_encoder, target_encoding_maps, feature_names):
    """Preprocess input data to match training preprocessing"""
    # Define defaults for all raw features
    defaults = {
        'Age': 35,
        'Gender': 'Male',
        'EducationBackground': 'Life Sciences',
        'MaritalStatus': 'Married',
        'EmpDepartment': 'Sales',
        'EmpJobRole': 'Sales Executive',
        'BusinessTravelFrequency': 'Travel_Rarely',
        'DistanceFromHome': 10,
        'EmpEducationLevel': 3,
        'EmpEnvironmentSatisfaction': 3,
        'EmpJobSatisfaction': 3,
        'EmpRelationshipSatisfaction': 3,
        'TotalWorkExperienceInYears': 10,
        'EmpWorkLifeBalance': 3,
        'ExperienceYearsAtThisCompany': 5,
        'ExperienceYearsInCurrentRole': 3,
        'YearsSinceLastPromotion': 2,
        'YearsWithCurrManager': 3,
        'EmpLastSalaryHikePercent': 15,
        'Attrition': 'No',
        'OverTime': 'No',
        'EmpHourlyRate': 65,
        'EmpJobInvolvement': 3,
        'EmpJobLevel': 2,
        'NumCompaniesWorked': 1,
        'TrainingTimesLastYear': 2
    }
    
    # Merge input with defaults
    full_data = {**defaults, **input_data}
    df = pd.DataFrame([full_data])
    
    # Calculate engineered features
    df['Tenure_to_Age_Ratio'] = df['ExperienceYearsAtThisCompany'] / df['Age']
    df['Total_Satisfaction'] = (df['EmpEnvironmentSatisfaction'] +
                               df['EmpJobSatisfaction'] +
                               df['EmpRelationshipSatisfaction']) / 3
    df['Career_Progress_Score'] = (df['EmpLastSalaryHikePercent'] / 100) * (1 / (df['YearsSinceLastPromotion'] + 1))
    
    # Label encode binary columns
    df['Attrition'] = 0 if df['Attrition'].iloc[0] == 'No' else 1
    df['OverTime'] = 0 if df['OverTime'].iloc[0] == 'No' else 1
    df['Gender'] = 0 if df['Gender'].iloc[0] == 'Female' else 1  # Assuming Female=0, Male=1
    
    # Target encode EmpJobRole (high cardinality)
    global_mean = 3.0  # Default fallback
    if 'EmpJobRole' in target_encoding_maps:
        role_map = target_encoding_maps['EmpJobRole']
        df['EmpJobRole_TargetEnc'] = df['EmpJobRole'].map(role_map).fillna(global_mean)
        df = df.drop(columns=['EmpJobRole'])
    
    # One-hot encode remaining categorical columns (only 4: EducationBackground, MaritalStatus, EmpDepartment, BusinessTravelFrequency)
    categorical_cols = ['EducationBackground', 'MaritalStatus', 'EmpDepartment', 'BusinessTravelFrequency']
    encoded = onehot_encoder.transform(df[categorical_cols])
    encoded_df = pd.DataFrame(encoded, columns=onehot_encoder.get_feature_names_out(categorical_cols), index=df.index)
    df = pd.concat([df.drop(columns=categorical_cols), encoded_df], axis=1)
    
    # Reorder columns to match the exact order expected by the model
    df = df[feature_names]
    
    return df

def main():
    # Load model artifacts
    model, scaler, feature_names, feature_defaults, onehot_encoder, target_encoding_maps = load_model_artifacts()
    if model is None:
        st.stop()
    
    # Show model info
    with st.sidebar:
        st.header("🎯 Model Info")
        st.info(f"Using top **{len(feature_names)}** most important features")
        st.write("**Key Factors:**")
        st.write("• Work-Life Balance")
        st.write("• Compensation")
        st.write("• Job Satisfaction")
        st.write("• Career Growth")
        st.write("• Work Environment")
    
    # Input form
    st.header("📋 Employee Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Basic Details")
        age = st.number_input("Age", 18, 70, 35)
        job_role = st.selectbox("Job Role", [
            "Sales Executive", "Research Scientist", "Laboratory Technician",
            "Manufacturing Director", "Healthcare Representative", "Manager",
            "Sales Representative", "Research Director", "Human Resources"
        ])
        hourly_rate = st.slider("Hourly Rate ($)", 30, 100, 65)
        distance_from_home = st.slider("Distance from Home (km)", 1, 50, 10)
        
        st.subheader("💼 Experience")
        total_experience = st.number_input("Total Experience (Years)", 0, 40, 10)
        company_experience = st.number_input("Years at Company", 0, 30, 5)
        current_role_exp = st.number_input("Years in Current Role", 0, 20, 3)
        
    with col2:
        st.subheader("📈 Career Progress")
        years_since_promotion = st.number_input("Years Since Last Promotion", 0, 15, 2)
        years_with_manager = st.number_input("Years with Current Manager", 0, 15, 3)
        salary_hike = st.slider("Last Salary Hike (%)", 10, 25, 15)
        
        st.subheader("😊 Satisfaction (1-4 scale)")
        work_life_balance = st.select_slider("Work-Life Balance", [1, 2, 3, 4], 3)
        env_satisfaction = st.select_slider("Environment", [1, 2, 3, 4], 3)
        job_satisfaction = st.select_slider("Job Satisfaction", [1, 2, 3, 4], 3)
        relationship_satisfaction = st.select_slider("Relationships", [1, 2, 3, 4], 3)
    
    # Predict button
    if st.button("🔮 Predict Performance", type="primary", use_container_width=True):
        # Prepare input data - ensure all required fields are included
        input_data = {
            'Age': age,
            'EmpJobRole': job_role,
            'EmpHourlyRate': hourly_rate,
            'DistanceFromHome': distance_from_home,
            'EmpEnvironmentSatisfaction': env_satisfaction,
            'EmpJobSatisfaction': job_satisfaction,
            'EmpRelationshipSatisfaction': relationship_satisfaction,
            'TotalWorkExperienceInYears': total_experience,
            'EmpWorkLifeBalance': work_life_balance,
            'ExperienceYearsAtThisCompany': company_experience,
            'ExperienceYearsInCurrentRole': current_role_exp,
            'YearsSinceLastPromotion': years_since_promotion,
            'YearsWithCurrManager': years_with_manager,
            'EmpLastSalaryHikePercent': salary_hike
        }
        
        # Debug: Show what we're sending
        with st.expander("🔍 Debug: Input Values"):
            st.json(input_data)
        
        try:
            # Process and predict
            processed_data = preprocess_input_v2(input_data, onehot_encoder, target_encoding_maps, feature_names)
            
            # Debug: Show processed data
            with st.expander("🔍 Debug: Processed Features (first 10)"):
                st.write(processed_data.iloc[0].head(10).to_dict())
            
            scaled_data = scaler.transform(processed_data)
            prediction = model.predict(scaled_data)[0]
            prediction_proba = model.predict_proba(scaled_data)[0]
            
            # Show results
            st.header("🎯 Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Predicted Rating", f"{prediction}/5")
            
            # Good performance probability (rating >= 3)
            good_performance_prob = sum(prediction_proba[i] for i, rating in enumerate(model.classes_) if rating >= 3)
            
            with col2:
                st.metric("Success Probability", f"{good_performance_prob:.0%}")
            
            with col3:
                recommendation = "✅ Recommend" if good_performance_prob >= 0.7 else "⚠️ Review" if good_performance_prob >= 0.5 else "❌ Risk"
                st.metric("Decision", recommendation)
            
            # Detailed breakdown
            st.subheader("🎲 Probability Details")
            prob_df = pd.DataFrame({
                'Rating': model.classes_,
                'Probability': (prediction_proba * 100).round(1)
            })
            st.bar_chart(prob_df.set_index('Rating'))
            
            # Interpretation
            if good_performance_prob >= 0.7:
                st.success(f"🎉 **Strong Candidate** - {good_performance_prob:.0%} chance of good performance")
            elif good_performance_prob >= 0.5:
                st.warning(f"⚠️ **Moderate Risk** - {good_performance_prob:.0%} chance of good performance")
            else:
                st.error(f"🚨 **High Risk** - Only {good_performance_prob:.0%} chance of good performance")
                
        except Exception as e:
            st.error(f"Prediction failed: {e}")

if __name__ == "__main__":
    main()