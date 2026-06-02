import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import statsmodels.api as sm

# ── Page Configuration ───────────────────────────────────────────
st.set_page_config(
    page_title="Youth Unemployment in Sri Lanka",
    page_icon="📊",
    layout="wide"
)

# ── Load & Preprocess Data ───────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("LFS-2023-25-Percent-Data-Without-Computer.csv")

    required_cols = [
        'MONTH', 'SECTOR', 'DISTRICT', 'PSU', 'HUNIT', 'HHOLD', 'SERNO',
        'SEX', 'BYEAR', 'BMONTH', 'AGE',
        'EDU', 'CUEDU', 'P21',
        'Q2', 'Q4', 'Q6_A',
        'Q47', 'Q48', 'Q50', 'Q51', 'Q52'
    ]
    df = df[[c for c in required_cols if c in df.columns]].copy()

    survey_cols = [
        'BMONTH', 'EDU', 'CUEDU', 'P21',
        'Q2', 'Q4', 'Q6_A',
        'Q47', 'Q48', 'Q50', 'Q51', 'Q52'
    ]
    for col in survey_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Filter youth aged 15-29
    df_youth = df[(df['AGE'] >= 15) & (df['AGE'] <= 29)].copy()

    # Derive Employment Status
    def derive_employment_status(row):
        if (row['Q2'] == 1) or (row['Q4'] == 1) or (row['Q6_A'] == 1):
            return 'Employed'
        elif (row['Q48'] == 1) and (row['Q51'] == 1):
            return 'Unemployed'
        else:
            return 'Not in Labour Force'

    df_youth['employment_status'] = df_youth.apply(derive_employment_status, axis=1)

    # Recode SECTOR
    df_youth['SECTOR'] = df_youth['SECTOR'].map({
        1: 'Urban', 2: 'Rural', 3: 'Estate'
    })

    # Recode DISTRICT
    district_labels = {
        11: 'Colombo', 12: 'Gampaha', 13: 'Kalutara',
        21: 'Kandy', 22: 'Matale', 23: 'Nuwara Eliya',
        31: 'Galle', 32: 'Matara', 33: 'Hambantota',
        41: 'Jaffna', 42: 'Mannar', 43: 'Vavuniya',
        44: 'Mullaitivu', 45: 'Kilinochchi',
        51: 'Batticaloa', 52: 'Ampara', 53: 'Trincomalee',
        61: 'Kurunegala', 62: 'Puttalam',
        71: 'Anuradhapura', 72: 'Polonnaruwa',
        81: 'Badulla', 82: 'Monaragala',
        91: 'Ratnapura', 92: 'Kegalle'
    }
    df_youth['DISTRICT'] = df_youth['DISTRICT'].map(district_labels)

    # Recode SEX
    df_youth['SEX'] = df_youth['SEX'].map({1: 'Male', 2: 'Female'})

    # Recode EDU labels
    edu_labels = {
        0.0: 'Studying / Studied Grade 1',
        1.0: 'Passed Grade 1', 2.0: 'Passed Grade 2',
        3.0: 'Passed Grade 3', 4.0: 'Passed Grade 4',
        5.0: 'Passed Grade 5', 6.0: 'Passed Grade 6',
        7.0: 'Passed Grade 7', 8.0: 'Passed Grade 8',
        9.0: 'Passed Grade 9', 10.0: 'Passed Grade 10',
        11.0: 'Passed G.C.E.(O/L)/ N.C.G.E.',
        12.0: 'Passed Grade 12',
        13.0: 'Passed G.C.E.(A/L)/ H.N.C.E.',
        14.0: 'Passed G.A.Q./G.S.Q.',
        15.0: 'Degree',
        16.0: 'Post Graduate Degree/ Diploma',
        17.0: 'Special educational Institutions',
        19.0: 'No Schooling'
    }
    df_youth['EDU'] = df_youth['EDU'].map(edu_labels)

    # Recode CUEDU
    cuedu_labels = {
        1: 'School',
        2: 'University',
        3: 'Other Educational Institution',
        4: 'Vocational / Technical Institution',
        5: 'Does not attend'
    }
    df_youth['CUEDU'] = df_youth['CUEDU'].map(cuedu_labels)

    # Recode P21
    df_youth['P21'] = df_youth['P21'].map({
        1: 'Currently studying/training',
        2: 'Not studying'
    })

    # Group EDU into 5 categories
    def recode_edu(edu):
        edu = str(edu).strip()
        if edu in [
            'No Schooling', 'Studying / Studied Grade 1',
            'Passed Grade 1', 'Passed Grade 2', 'Passed Grade 3',
            'Passed Grade 4', 'Passed Grade 5'
        ]:
            return 'Grade 5 or Below'
        elif edu in [
            'Passed Grade 6', 'Passed Grade 7', 'Passed Grade 8',
            'Passed Grade 9', 'Passed Grade 10'
        ]:
            return 'Grade 6-10'
        elif edu in ['Passed G.C.E.(O/L)/ N.C.G.E.']:
            return 'G.C.E.(O/L)'
        elif edu in ['Passed Grade 12', 'Passed G.C.E.(A/L)/ H.N.C.E.']:
            return 'G.C.E.(A/L)'
        else:
            return 'Degree / Education Institute'

    # Labour force dataset
    df_lf = df_youth[
        df_youth['employment_status'].isin(['Employed', 'Unemployed'])
    ].copy()

    df_lf['EDU_group'] = df_lf['EDU'].apply(recode_edu)

    # Add PROVINCE
    district_to_province = {
        'Colombo': 'Western', 'Gampaha': 'Western', 'Kalutara': 'Western',
        'Kandy': 'Central', 'Matale': 'Central', 'Nuwara Eliya': 'Central',
        'Galle': 'Southern', 'Matara': 'Southern', 'Hambantota': 'Southern',
        'Jaffna': 'Northern', 'Kilinochchi': 'Northern', 'Mannar': 'Northern',
        'Mullaitivu': 'Northern', 'Vavuniya': 'Northern',
        'Trincomalee': 'Eastern', 'Batticaloa': 'Eastern', 'Ampara': 'Eastern',
        'Kurunegala': 'North Western', 'Puttalam': 'North Western',
        'Anuradhapura': 'North Central', 'Polonnaruwa': 'North Central',
        'Badulla': 'Uva', 'Monaragala': 'Uva',
        'Ratnapura': 'Sabaragamuwa', 'Kegalle': 'Sabaragamuwa'
    }
    df_lf['PROVINCE'] = df_lf['DISTRICT'].map(district_to_province)

    # Binary response variable
    df_lf['unemployed'] = df_lf['employment_status'].map({
        'Employed': 0, 'Unemployed': 1
    })

    return df_youth, df_lf

df_youth, df_lf = load_data()

# ── Sidebar Navigation ───────────────────────────────────────────
st.sidebar.title("📋 Navigation")
page = st.sidebar.radio("Go to", [
    "Home",
    "Data Explorer",
    "Visualisations",
    "Logistic Regression",
    "SMOTE + Decision Tree"
])

# ════════════════════════════════════════════════════════════════
# HOME
# ════════════════════════════════════════════════════════════════
if page == "Home":
    st.title("Youth Unemployment Patterns in Sri Lanka")
    st.markdown("""
    This application explores **youth unemployment patterns in Sri Lanka**
    using data from the **Labour Force Survey (LFS) 2023**, conducted by the
    Department of Census and Statistics.

    ### What you can do in this app:
    - 📊 **Explore the dataset** with filters and summaries
    - 📈 **Visualise** unemployment patterns by gender, sector, district and more
    - 🤖 **Run Logistic Regression** to identify factors associated with youth unemployment
    - 🆕 **SMOTE + Decision Tree** — an improved model that better handles class imbalance
    """)

    st.markdown("---")
    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Youth (15–29)", df_youth.shape[0])
    col2.metric("Labour Force Youth", df_lf.shape[0])
    col3.metric("Unemployed Youth",
                int((df_lf['employment_status'] == 'Unemployed').sum()))
    col4.metric("Employed Youth",
                int((df_lf['employment_status'] == 'Employed').sum()))

# ════════════════════════════════════════════════════════════════
# DATA EXPLORER
# ════════════════════════════════════════════════════════════════
elif page == "Data Explorer":
    st.title("Data Explorer")
    st.markdown("Use the filters below to explore the youth labour force dataset.")

    # Row 1 filters
    col1, col2, col3 = st.columns(3)
    with col1:
        gender_filter = st.multiselect(
            "Gender",
            options=['Male', 'Female'],
            default=['Male', 'Female']
        )
    with col2:
        sector_filter = st.multiselect(
            "Sector",
            options=['Urban', 'Rural', 'Estate'],
            default=['Urban', 'Rural', 'Estate']
        )
    with col3:
        status_filter = st.multiselect(
            "Employment Status",
            options=['Employed', 'Unemployed'],
            default=['Employed', 'Unemployed']
        )

    # Row 2 filters
    col4, col5 = st.columns(2)
    with col4:
        age_filter = st.slider("Age Range", 15, 29, (15, 29))
    with col5:
        edu_options = [
            'Grade 5 or Below', 'Grade 6-10', 'G.C.E.(O/L)',
            'G.C.E.(A/L)', 'Degree / Education Institute'
        ]
        edu_filter = st.multiselect(
            "Education Level",
            options=edu_options,
            default=edu_options
        )

    # Apply filters
    filtered_df = df_lf.copy()
    if gender_filter:
        filtered_df = filtered_df[filtered_df['SEX'].isin(gender_filter)]
    if sector_filter:
        filtered_df = filtered_df[filtered_df['SECTOR'].isin(sector_filter)]
    if status_filter:
        filtered_df = filtered_df[filtered_df['employment_status'].isin(status_filter)]
    if edu_filter:
        filtered_df = filtered_df[filtered_df['EDU_group'].isin(edu_filter)]
    filtered_df = filtered_df[
        (filtered_df['AGE'] >= age_filter[0]) &
        (filtered_df['AGE'] <= age_filter[1])
    ]

    # Summary metrics
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", filtered_df.shape[0])
    col2.metric("Unemployed",
                int((filtered_df['employment_status'] == 'Unemployed').sum()))
    col3.metric("Employed",
                int((filtered_df['employment_status'] == 'Employed').sum()))

    # Data table
    st.markdown("---")
    st.subheader("Filtered Data")
    display_cols = ['AGE', 'SEX', 'SECTOR', 'DISTRICT', 'PROVINCE',
                    'EDU_group', 'CUEDU', 'employment_status']
    st.dataframe(
        filtered_df[[c for c in display_cols if c in filtered_df.columns]],
        use_container_width=True
    )
    st.caption(f"Showing {filtered_df.shape[0]} records")

# ════════════════════════════════════════════════════════════════
# VISUALISATIONS
# ════════════════════════════════════════════════════════════════
elif page == "Visualisations":
    st.title("Interactive Visualisations")
    st.markdown("Explore youth unemployment patterns across different dimensions.")

    unemp_youth = df_lf[df_lf['employment_status'] == 'Unemployed']

    viz_choice = st.selectbox("Select a Visualisation", [
        "Unemployment by Gender",
        "Unemployment by Sector",
        "Unemployment by Age",
        "Unemployment by Education Level",
        "Unemployment by District (Top 10)"
    ])

    if viz_choice == "Unemployment by Gender":
        sex_counts = unemp_youth['SEX'].value_counts()
        fig = px.pie(
            values=sex_counts.values,
            names=sex_counts.index,
            title="Sex-wise Distribution of Unemployed Youth (%)",
            color_discrete_sequence=['#0B3C5D', '#6BAED6']
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info(
            "💡 Among unemployed youth, females account for 53.4% and males for 46.6%. "
            "This indicates that young women face slightly greater difficulty in securing "
            "employment, which may be linked to social expectations, family responsibilities, "
            "and limited access to suitable job opportunities."
        )

    elif viz_choice == "Unemployment by Sector":
        sector_counts = unemp_youth['SECTOR'].value_counts()
        sector_pct = (sector_counts / sector_counts.sum() * 100).round(1)
        fig = px.bar(
            x=sector_pct.index, y=sector_pct.values,
            labels={'x': 'Sector', 'y': 'Percentage of Unemployed Youth (%)'},
            title="Youth Unemployment by Sector",
            color_discrete_sequence=['#0B3C5D'],
            text=sector_pct.values
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
        st.info(
            "💡 The majority of unemployed youth (79.9%) reside in rural areas, "
            "followed by urban areas (14.8%) and the estate sector (5.3%). "
            "This highlights the limited employment opportunities available "
            "outside urban centres, especially in rural communities."
        )

    elif viz_choice == "Unemployment by Age":
        age_counts = unemp_youth['AGE'].value_counts().sort_index()
        age_pct = (age_counts / age_counts.sum() * 100).round(1)
        fig = px.bar(
            x=age_pct.index, y=age_pct.values,
            labels={'x': 'Age', 'y': 'Percentage of Unemployed Youth (%)'},
            title="Age Distribution of Unemployed Youth",
            color_discrete_sequence=['#0B3C5D'],
            text=age_pct.values
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
        st.info(
            "💡 Youth unemployment is highest among those aged 21–23. "
            "This is the period when many young people complete their education "
            "and enter the labour market for the first time, often struggling to "
            "find suitable employment. Unemployment gradually declines after age 24 "
            "as young people gain experience and find jobs over time."
        )

    elif viz_choice == "Unemployment by Education Level":
        edu_order = [
            'Grade 5 or Below', 'Grade 6-10', 'G.C.E.(O/L)',
            'G.C.E.(A/L)', 'Degree / Education Institute'
        ]

        # Count of unemployed youth in each education group
        edu_counts = unemp_youth['EDU_group'].value_counts()
        edu_pct = (edu_counts / edu_counts.sum() * 100).round(1)
        edu_pct = edu_pct.reindex(
            [e for e in edu_order if e in edu_pct.index]
        ).dropna()

        fig = px.bar(
            x=edu_pct.index,
            y=edu_pct.values,
            labels={
                'x': 'Highest Completed Education Level',
                'y': 'Percentage of Unemployed Youth (%)'
            },
            title="Distribution of Unemployed Youth by Highest Completed Education Level",
            color_discrete_sequence=['#0B3C5D'],
            text=edu_pct.values
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
        st.info(
            "💡 This chart shows the distribution of unemployed youth based on their "
            "highest completed education qualification. "
            "The largest share of unemployed youth (50.8%) have G.C.E. (A/L) as their "
            "highest qualification, followed by Grade 6–10 (24.3%). "
            "In contrast, youth who completed a degree or higher education account for "
            "only 13.8% of unemployed youth. "
            "This pattern suggests that degree-level qualifications are associated with "
            "better employment outcomes, while youth who completed only up to A/L or "
            "lower qualification levels make up the majority of the unemployed. "
            "This points to a mismatch between mid-level education qualifications "
            "and the skills demanded by the labour market."
        )

    elif viz_choice == "Unemployment by District (Top 10)":
        district_counts = unemp_youth['DISTRICT'].value_counts()
        district_pct = (district_counts / district_counts.sum() * 100).round(1)
        top10 = district_pct.head(10)
        fig = px.bar(
            x=top10.index, y=top10.values,
            labels={'x': 'District', 'y': 'Percentage of Unemployed Youth (%)'},
            title="Top 10 Districts – Youth Unemployment",
            color_discrete_sequence=['#0B3C5D'],
            text=top10.values
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
        st.info(
            "💡 Hambantota records the highest share of unemployed youth, "
            "followed by Colombo, Kandy, and Matara. "
            "These regional differences reflect inequalities in economic activity, "
            "access to education, and availability of employment opportunities across districts."
        )

# ════════════════════════════════════════════════════════════════
# LOGISTIC REGRESSION
# ════════════════════════════════════════════════════════════════
elif page == "Logistic Regression":
    st.title("Logistic Regression")
    st.markdown("""
    Logistic regression is used here to identify which factors are
    associated with the likelihood of a young person being unemployed.
    The response variable is binary: **0 = Employed, 1 = Unemployed**.

    Two models are compared:
    - **Baseline Model** — trained without any adjustment for class imbalance
    - **Weighted Model** — applies higher weight to the unemployed class
      to improve detection of unemployed youth

    All predictor variables are included: **Age, Sex, Education Level,
    Sector, Province, and Current Study Status (P21)**.
    """)

    st.markdown("---")

    run_lr = st.button("Run Logistic Regression Models")

    if run_lr:
        # Prepare data
        predictor_vars = ['AGE', 'SEX', 'EDU_group', 'SECTOR', 'PROVINCE', 'P21']
        model_df = df_lf[predictor_vars + ['unemployed']].dropna()
        X = model_df[predictor_vars]
        y = model_df['unemployed']
        X_encoded = pd.get_dummies(X, drop_first=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=0.3, random_state=42
        )

        # Baseline model
        base_model = LogisticRegression(max_iter=1000)
        base_model.fit(X_train, y_train)
        y_pred_base = base_model.predict(X_test)

        # Weighted model
        weighted_model = LogisticRegression(max_iter=1000, class_weight='balanced')
        weighted_model.fit(X_train, y_train)
        y_pred_weighted = weighted_model.predict(X_test)

        # ── Model Performance Comparison ──────────────────────
        st.subheader("Model Performance Comparison")

        acc_base     = accuracy_score(y_test, y_pred_base)
        acc_weighted = accuracy_score(y_test, y_pred_weighted)
        rep_base     = classification_report(y_test, y_pred_base,     output_dict=True)
        rep_weighted = classification_report(y_test, y_pred_weighted, output_dict=True)

        comparison_df = pd.DataFrame({
            'Metric': [
                'Accuracy',
                'Recall (Unemployed)',
                'Precision (Unemployed)',
                'F1-Score (Unemployed)'
            ],
            'Baseline Model': [
                f"{acc_base:.1%}",
                f"{rep_base['1']['recall']:.2f}",
                f"{rep_base['1']['precision']:.2f}",
                f"{rep_base['1']['f1-score']:.2f}"
            ],
            'Weighted Model': [
                f"{acc_weighted:.1%}",
                f"{rep_weighted['1']['recall']:.2f}",
                f"{rep_weighted['1']['precision']:.2f}",
                f"{rep_weighted['1']['f1-score']:.2f}"
            ]
        })
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        st.info(
            "💡 The baseline model has high overall accuracy but fails to detect "
            "unemployed youth (recall = 0.00) because the dataset is heavily imbalanced — "
            "there are far more employed than unemployed youth. "
            "The weighted model trades some overall accuracy for a much better ability "
            "to identify unemployed youth (higher recall)."
        )

        # ── Confusion Matrices ────────────────────────────────
        st.markdown("---")
        st.subheader("Confusion Matrices")

        col1, col2 = st.columns(2)
        with col1:
            cm_base = confusion_matrix(y_test, y_pred_base)
            fig_cm_base = px.imshow(
                cm_base,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Employed', 'Unemployed'],
                y=['Employed', 'Unemployed'],
                text_auto=True,
                color_continuous_scale='Blues',
                title="Baseline Model"
            )
            st.plotly_chart(fig_cm_base, use_container_width=True)

        with col2:
            cm_weighted = confusion_matrix(y_test, y_pred_weighted)
            fig_cm_weighted = px.imshow(
                cm_weighted,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Employed', 'Unemployed'],
                y=['Employed', 'Unemployed'],
                text_auto=True,
                color_continuous_scale='Blues',
                title="Weighted Model"
            )
            st.plotly_chart(fig_cm_weighted, use_container_width=True)

        # ── Coefficients with P-values ─────────────────────────
        st.markdown("---")
        st.subheader("Model Coefficients with Statistical Significance")
        st.markdown("""
        The table below shows each predictor variable, its coefficient,
        and whether it is **statistically significant** (p-value < 0.05).
        - A **positive coefficient** increases the likelihood of being unemployed
        - A **negative coefficient** decreases the likelihood of being unemployed
        - **p-value < 0.05** means the variable has a statistically significant
          association with unemployment
        """)

        # statsmodels for p-values
        X_sm = sm.add_constant(X_encoded.astype(float))
        sm_model = sm.Logit(y.loc[X_encoded.index], X_sm)
        sm_result = sm_model.fit(disp=0)

        coef_df = pd.DataFrame({
            'Variable':    sm_result.params.index[1:],
            'Coefficient': sm_result.params.values[1:].round(3),
            'P-Value':     sm_result.pvalues.values[1:].round(3)
        })

        def sig_label(p):
            if p < 0.001:
                return '🟢 *** (p < 0.001)'
            elif p < 0.01:
                return '🟢 ** (p < 0.01)'
            elif p < 0.05:
                return '🟢 * (p < 0.05)'
            else:
                return '🔴 Not significant'

        coef_df['Significance'] = coef_df['P-Value'].apply(sig_label)
        coef_df = coef_df.sort_values('P-Value')

        st.dataframe(coef_df, use_container_width=True, hide_index=True)
        st.caption(
            "🟢 = statistically significant (p < 0.05)   |   "
            "🔴 = not statistically significant"
        )

        # Bar chart — significant variables only
        sig_df = coef_df[coef_df['P-Value'] < 0.05].sort_values('Coefficient')
        if len(sig_df) > 0:
            fig_coef = px.bar(
                sig_df,
                x='Coefficient', y='Variable',
                orientation='h',
                title="Statistically Significant Predictors Only (p < 0.05)",
                color='Coefficient',
                color_continuous_scale='RdBu',
                text='Coefficient'
            )
            fig_coef.update_traces(textposition='outside')
            st.plotly_chart(fig_coef, use_container_width=True)
        else:
            st.info("No statistically significant predictors found.")

        # ── Interpretation ────────────────────────────────────
        st.markdown("---")
        st.subheader("Interpretation")
        st.markdown("""
        Based on the statistically significant predictors (🟢, p < 0.05):

        - **Gender (Male):** Male youth have a significantly lower likelihood of being
          unemployed compared to female youth — female youth face a higher unemployment risk.
        - **Province (Southern & Uva):** Youth in Southern and Uva provinces have a
          significantly higher likelihood of being unemployed compared to those in
          Central Province, reflecting regional labour market disparities.
        - **Sector (Urban & Rural):** Youth in urban and rural sectors have a lower
          unemployment risk compared to those in the estate sector.
        - **Age:** As age increases, the likelihood of unemployment decreases significantly —
          older youth within the 15–29 age group are more likely to have secured employment.
        - **Education:** Youth with lower education qualifications show a higher
          unemployment risk compared to degree holders.

        > Variables marked with 🔴 are **not statistically significant**.
        Their association with unemployment may be due to chance and should
        not be used to draw firm conclusions.
        """)

# ════════════════════════════════════════════════════════════════
# SMOTE + DECISION TREE
# ════════════════════════════════════════════════════════════════
elif page == "SMOTE + Decision Tree":
    st.title("SMOTE + Decision Tree")

    st.markdown("""
    ### What is this page about?

    The dataset used in this study has a **class imbalance problem** —
    there are far more employed youth (1,239) than unemployed youth (189).
    When a model is trained on imbalanced data, it tends to predict
    "Employed" for almost everyone because that is the majority class.
    This means unemployed youth are often missed.

    This page addresses that problem using two techniques:

    **SMOTE (Synthetic Minority Oversampling Technique)**
    SMOTE creates new artificial data points for the minority class
    (unemployed youth) so that both classes are equal in size before
    training. It does not simply copy existing data — instead it generates
    new synthetic examples based on patterns already present in the data.

    **Decision Tree Classifier**
    A Decision Tree makes predictions by asking a series of yes/no questions
    about the data — similar to a flowchart. For example:
    *"Is the person female? Is she from the Southern province?
    Is her highest qualification A/L?"*
    Each path through the tree leads to a prediction of Employed or Unemployed.
    """)

    st.markdown("---")
    st.subheader("Model Settings")

    col1, col2 = st.columns(2)
    with col1:
        max_depth = st.slider(
            "Decision Tree Max Depth",
            min_value=2, max_value=10, value=5,
            help=(
                "Controls how many levels of questions the decision tree is allowed "
                "to ask. A depth of 2 means the tree asks only 2 questions before "
                "making a prediction. Higher depth = more complex model but risks "
                "memorising the training data rather than learning general patterns."
            )
        )
    with col2:
        test_size = st.slider(
            "Test Set Size (%)",
            min_value=20, max_value=40, value=30,
            help=(
                "The data is split into a training set (used to build the model) "
                "and a test set (used to evaluate performance on unseen data). "
                "30% means 30% of the data is kept for testing and 70% for training."
            )
        )

    st.info(
        f"With current settings: the model trains on **{100 - test_size}%** "
        f"of the data and tests on **{test_size}%**. "
        f"The decision tree will ask at most **{max_depth} levels** of questions."
    )

    run_smote = st.button("Run SMOTE + Decision Tree Model")

    if run_smote:
        try:
            from imblearn.over_sampling import SMOTE
            from sklearn.tree import DecisionTreeClassifier

            # Prepare data
            predictor_vars = ['AGE', 'SEX', 'EDU_group', 'SECTOR', 'PROVINCE', 'P21']
            model_df = df_lf[predictor_vars + ['unemployed']].dropna()
            X = model_df[predictor_vars]
            y = model_df['unemployed']
            X_encoded = pd.get_dummies(X, drop_first=True)

            X_train, X_test, y_train, y_test = train_test_split(
                X_encoded, y,
                test_size=test_size / 100,
                random_state=42
            )

            # Apply SMOTE on training data only
            smote = SMOTE(random_state=42)
            X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

            # Train Decision Tree
            dt_model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
            dt_model.fit(X_train_smote, y_train_smote)
            y_pred_dt = dt_model.predict(X_test)

            # Weighted Logistic Regression for comparison
            log_model = LogisticRegression(max_iter=1000, class_weight='balanced')
            log_model.fit(X_train, y_train)
            y_pred_log = log_model.predict(X_test)

            # ── Before vs After SMOTE ─────────────────────────────
            st.markdown("---")
            st.subheader("Class Distribution — Before vs After SMOTE")

            before_counts = y_train.value_counts()
            after_counts  = pd.Series(y_train_smote).value_counts()

            col1, col2 = st.columns(2)
            with col1:
                fig_before = px.bar(
                    x=['Employed', 'Unemployed'],
                    y=[before_counts.get(0, 0), before_counts.get(1, 0)],
                    title="Before SMOTE (Original Training Data)",
                    labels={'x': 'Class', 'y': 'Count'},
                    color=['Employed', 'Unemployed'],
                    color_discrete_map={
                        'Employed': '#0B3C5D', 'Unemployed': '#6BAED6'
                    },
                    text=[before_counts.get(0, 0), before_counts.get(1, 0)]
                )
                fig_before.update_traces(textposition='outside')
                fig_before.update_layout(showlegend=False)
                st.plotly_chart(fig_before, use_container_width=True)

            with col2:
                fig_after = px.bar(
                    x=['Employed', 'Unemployed'],
                    y=[after_counts.get(0, 0), after_counts.get(1, 0)],
                    title="After SMOTE (Balanced Training Data)",
                    labels={'x': 'Class', 'y': 'Count'},
                    color=['Employed', 'Unemployed'],
                    color_discrete_map={
                        'Employed': '#0B3C5D', 'Unemployed': '#6BAED6'
                    },
                    text=[after_counts.get(0, 0), after_counts.get(1, 0)]
                )
                fig_after.update_traces(textposition='outside')
                fig_after.update_layout(showlegend=False)
                st.plotly_chart(fig_after, use_container_width=True)

            st.info(
                f"Before SMOTE: training data had {before_counts.get(0,0)} employed "
                f"vs {before_counts.get(1,0)} unemployed youth. "
                f"After SMOTE: both classes have {after_counts.get(0,0)} samples each. "
                f"The extra unemployed samples are synthetic — created by SMOTE based on "
                f"patterns already present in the real data. "
                f"SMOTE is applied only to the training data, never to the test data, "
                f"so the model evaluation remains fair and unbiased."
            )

            # ── Model Comparison ──────────────────────────────────
            st.markdown("---")
            st.subheader("Model Comparison")

            acc_log = accuracy_score(y_test, y_pred_log)
            acc_dt  = accuracy_score(y_test, y_pred_dt)
            rep_log = classification_report(y_test, y_pred_log, output_dict=True)
            rep_dt  = classification_report(y_test, y_pred_dt,  output_dict=True)

            recall_log    = rep_log['1']['recall']
            recall_dt     = rep_dt['1']['recall']
            precision_log = rep_log['1']['precision']
            precision_dt  = rep_dt['1']['precision']
            f1_log        = rep_log['1']['f1-score']
            f1_dt         = rep_dt['1']['f1-score']

            comp_df = pd.DataFrame({
                'Metric': [
                    'Accuracy',
                    'Recall (Unemployed)',
                    'Precision (Unemployed)',
                    'F1-Score (Unemployed)'
                ],
                'Weighted Logistic Regression': [
                    f"{acc_log:.1%}",
                    f"{recall_log:.2f}",
                    f"{precision_log:.2f}",
                    f"{f1_log:.2f}"
                ],
                'SMOTE + Decision Tree': [
                    f"{acc_dt:.1%}",
                    f"{recall_dt:.2f}",
                    f"{precision_dt:.2f}",
                    f"{f1_dt:.2f}"
                ]
            })
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            fig_comp = go.Figure(data=[
                go.Bar(
                    name='Weighted Logistic Regression',
                    x=['Accuracy', 'Recall', 'Precision', 'F1-Score'],
                    y=[acc_log, recall_log, precision_log, f1_log],
                    marker_color='#0B3C5D',
                    text=[f"{v:.2f}" for v in [acc_log, recall_log, precision_log, f1_log]],
                    textposition='outside'
                ),
                go.Bar(
                    name='SMOTE + Decision Tree',
                    x=['Accuracy', 'Recall', 'Precision', 'F1-Score'],
                    y=[acc_dt, recall_dt, precision_dt, f1_dt],
                    marker_color='#6BAED6',
                    text=[f"{v:.2f}" for v in [acc_dt, recall_dt, precision_dt, f1_dt]],
                    textposition='outside'
                )
            ])
            fig_comp.update_layout(
                barmode='group',
                title='Model Performance Comparison',
                yaxis_title='Score',
                yaxis=dict(range=[0, 1.2])
            )
            st.plotly_chart(fig_comp, use_container_width=True)

            # ── Confusion Matrices ────────────────────────────────
            st.markdown("---")
            st.subheader("Confusion Matrices")

            col1, col2 = st.columns(2)
            with col1:
                cm_log = confusion_matrix(y_test, y_pred_log)
                fig_cm_log = px.imshow(
                    cm_log,
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=['Employed', 'Unemployed'],
                    y=['Employed', 'Unemployed'],
                    text_auto=True,
                    color_continuous_scale='Blues',
                    title="Weighted Logistic Regression"
                )
                st.plotly_chart(fig_cm_log, use_container_width=True)

            with col2:
                cm_dt = confusion_matrix(y_test, y_pred_dt)
                fig_cm_dt = px.imshow(
                    cm_dt,
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=['Employed', 'Unemployed'],
                    y=['Employed', 'Unemployed'],
                    text_auto=True,
                    color_continuous_scale='Greens',
                    title="SMOTE + Decision Tree"
                )
                st.plotly_chart(fig_cm_dt, use_container_width=True)

            # ── Feature Importance ────────────────────────────────
            st.markdown("---")
            st.subheader("Feature Importance — Decision Tree")
            st.markdown(
                "Feature importance shows which variables the Decision Tree "
                "found most useful when making predictions. "
                "A higher value means the variable had more influence "
                "on the model's decisions."
            )

            feat_imp = pd.DataFrame({
                'Feature':    X_encoded.columns,
                'Importance': dt_model.feature_importances_
            }).sort_values('Importance', ascending=True).tail(10)

            fig_feat = px.bar(
                feat_imp,
                x='Importance', y='Feature',
                orientation='h',
                title="Top 10 Most Important Features (Decision Tree)",
                color='Importance',
                color_continuous_scale='Blues'
            )
            st.plotly_chart(fig_feat, use_container_width=True)

            # ── Interpretation ────────────────────────────────────
            st.markdown("---")
            st.subheader("Interpretation")

            if recall_dt > recall_log:
                recall_comparison = (
                    f"The SMOTE + Decision Tree achieved a higher recall "
                    f"(**{recall_dt:.2f}**) compared to the Weighted Logistic "
                    f"Regression (**{recall_log:.2f}**), meaning it was better "
                    f"at identifying unemployed youth."
                )
            elif recall_dt == recall_log:
                recall_comparison = (
                    f"Both models achieved the same recall (**{recall_dt:.2f}**) "
                    f"for identifying unemployed youth."
                )
            else:
                recall_comparison = (
                    f"In this run, the Weighted Logistic Regression achieved a "
                    f"higher recall (**{recall_log:.2f}**) than the SMOTE + "
                    f"Decision Tree (**{recall_dt:.2f}**). "
                    f"This is not unusual — SMOTE + Decision Tree does not always "
                    f"outperform a weighted logistic regression model, particularly "
                    f"on small datasets. With only 189 unemployed youth in this "
                    f"dataset, the synthetic samples created by SMOTE may not always "
                    f"capture real patterns well enough to surpass a simpler weighted "
                    f"model. You can try adjusting the Max Depth or Test Set Size "
                    f"to see if results change."
                )

            st.markdown(f"""
            **Class balancing with SMOTE:**
            The original training data had {before_counts.get(0,0)} employed vs
            {before_counts.get(1,0)} unemployed youth. SMOTE created synthetic
            unemployed samples to bring both classes to {after_counts.get(0,0)} each,
            giving the Decision Tree an equal chance to learn from both groups.

            **Model comparison:**
            {recall_comparison}

            **Feature importance:**
            The feature importance chart shows which variables the Decision Tree
            considered most useful. Variables with higher importance scores played
            a stronger role in predicting whether a youth is employed or unemployed.

            > **Limitation:** SMOTE generates synthetic data points that may not
            perfectly represent real unemployed youth. The model should be treated
            as a guide rather than a definitive classifier, and results should always
            be considered alongside real-world context.
            """)

        except ImportError:
            st.error(
                "The imbalanced-learn library is not installed. "
                "Please run this in Anaconda Prompt and restart the app:\n\n"
                "pip install imbalanced-learn"
            )