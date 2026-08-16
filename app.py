from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from credit_model import (
    CATEGORICAL_COLUMNS,
    CreditRiskModel,
    data_quality_report,
    validate_dataframe,
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "model_credit.pkl"
DEFAULT_DATA_PATH = APP_DIR / "data" / "credit_risk_dataset.csv"

st.set_page_config(
    page_title="Credit Risk • Pur Python",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 1. Chargement du modèle (mis en cache, aucune JVM, quasi instantané)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle de scoring...")
def get_model() -> CreditRiskModel:
    return CreditRiskModel(MODEL_PATH)


try:
    model = get_model()
    MODEL_OK = True
    MODEL_ERROR = None
except Exception as exc:  # noqa: BLE001
    MODEL_OK = False
    MODEL_ERROR = str(exc)

# ---------------------------------------------------------------------------
# 2. CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.stApp { background: #f4f7fc; }
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b2f6b 0%, #1256b5 100%);
}
section[data-testid="stSidebar"] * { color: white !important; }
.hero {
    background: linear-gradient(135deg, #0b2f6b 0%, #1769e0 100%);
    padding: 28px 32px; border-radius: 20px; color: white; margin-bottom: 24px;
    box-shadow: 0 12px 30px rgba(23,105,224,.18);
}
.hero h1 { margin: 0; font-size: 2.1rem; }
.hero p { margin: 8px 0 0; opacity: .9; }
.card {
    background: white; border: 1px solid #e4edfb; border-radius: 16px;
    padding: 20px; box-shadow: 0 8px 24px rgba(22,64,120,.07); margin-bottom: 16px;
}
.metric-title { color: #6680a8; font-size: .8rem; font-weight: 700; text-transform: uppercase; }
.metric-value { color: #0b2f6b; font-size: 1.7rem; font-weight: 800; margin-top: 4px; }
.ok  { background:#ecfdf5; border:1px solid #a7f3d0; color:#047857; border-radius:12px; padding:12px 16px; font-weight:700; }
.bad { background:#fff7ed; border:1px solid #fed7aa; color:#c2410c; border-radius:12px; padding:12px 16px; font-weight:700; }
.small-note { color:#6b7f9e; font-size:.9rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 3. Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 💳 Credit Risk")
    st.caption("Streamlit pur Python — sans Spark, sans Docker")
    st.divider()

    if MODEL_OK:
        st.success("Modèle chargé")
        st.caption(f"Arbres : {model.n_trees}")
        st.caption(f"Features : {model.b['num_features']}")
    else:
        st.error("Échec du chargement du modèle")
        st.caption("Voir la page Architecture pour le diagnostic.")

    page = st.radio(
        "Navigation",
        ["📊 Tableau de bord", "📁 Explorer un dataset", "🎯 Prédiction individuelle", "ℹ️ Architecture"],
    )

# ---------------------------------------------------------------------------
# 4. Hero
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>Analyse du risque de crédit</h1>
    <p>Random Forest (100 arbres) réimplémenté en pur Python/numpy — même pipeline
    que le modèle Spark ML d'origine, aucune JVM requise</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_OK:
    st.error("Le modèle n'a pas pu être chargé.")
    with st.expander("Message d'erreur", expanded=True):
        st.code(MODEL_ERROR or "Erreur inconnue")
    st.stop()

# ---------------------------------------------------------------------------
# 5. PAGE — Tableau de bord
# ---------------------------------------------------------------------------
if page == "📊 Tableau de bord":
    st.subheader("Vue d'ensemble")
    c1, c2, c3, c4 = st.columns(4)
    for col, title, value in [
        (c1, "Moteur", "Random Forest"),
        (c2, "Implémentation", "Python / numpy"),
        (c3, "Frontend", "Streamlit"),
        (c4, "Nombre d'arbres", str(model.n_trees)),
    ]:
        with col:
            st.markdown(
                f'<div class="card"><div class="metric-title">{title}</div>'
                f'<div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("""
    <div class="card">
        <b>Workflow recommandé</b><br><br>
        1. <b>Explorer un dataset</b> → dataset par défaut ou upload d'un CSV,
           avec un rapport de qualité des données (valeurs manquantes, doublons)<br>
        2. <b>Prédiction individuelle</b> → formulaire pour un client unique + jauge de risque<br>
        3. Les prédictions batch se lancent directement depuis la page d'exploration,
           calculées instantanément (vectorisé numpy, sans cluster Spark)
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 6. PAGE — Explorer un dataset
# ---------------------------------------------------------------------------
elif page == "📁 Explorer un dataset":
    st.subheader("Explorer un jeu de données")
    st.markdown(
        '<p class="small-note">Utilisez le jeu de données par défaut fourni avec l\'application, '
        'ou chargez votre propre CSV.</p>',
        unsafe_allow_html=True,
    )

    source = st.radio(
        "Source des données",
        ["📦 Dataset par défaut", "⬆️ Charger mon propre CSV"],
        horizontal=True,
    )

    df = None
    if source == "📦 Dataset par défaut":
        if DEFAULT_DATA_PATH.exists():
            df = pd.read_csv(DEFAULT_DATA_PATH)
            st.success(f"Dataset par défaut chargé : **{len(df):,}** lignes • **{len(df.columns)}** colonnes")
        else:
            st.error(f"Le fichier de données par défaut est introuvable ({DEFAULT_DATA_PATH.name}).")
    else:
        uploaded = st.file_uploader("Choisir un fichier CSV", type=["csv"])
        if uploaded:
            try:
                df = pd.read_csv(BytesIO(uploaded.getvalue()))
                st.success(f"Fichier chargé : **{len(df):,}** lignes • **{len(df.columns)}** colonnes")
            except Exception as e:
                st.error(f"Impossible de lire le fichier : {e}")

    if df is not None:
        # ---------- Bouton : qualité des données ----------
        st.markdown("### Qualité des données")
        if st.button("🔍 Analyser la qualité du dataset (valeurs manquantes / doublons)", use_container_width=True):
            report = data_quality_report(df)
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Lignes", f"{report['rows']:,}")
            q2.metric("Colonnes", report["columns"])
            q3.metric("Valeurs manquantes", f"{report['missing_total']:,}")
            q4.metric("Lignes dupliquées", f"{report['duplicate_rows']:,}")

            if report["missing_total"] > 0:
                st.markdown("**Valeurs manquantes par colonne**")
                missing_df = report["missing_by_column"].rename("valeurs manquantes").to_frame()
                missing_df["% du dataset"] = (missing_df["valeurs manquantes"] / report["rows"] * 100).round(2)
                st.dataframe(missing_df, use_container_width=True)
            else:
                st.markdown('<div class="ok">Aucune valeur manquante détectée.</div>', unsafe_allow_html=True)

            if report["duplicate_rows"] > 0:
                st.markdown(f'<div class="bad">{report["duplicate_rows"]} ligne(s) dupliquée(s) détectée(s).</div>', unsafe_allow_html=True)
                st.dataframe(df[df.duplicated(keep=False)].sort_values(list(df.columns)), use_container_width=True)
            else:
                st.markdown('<div class="ok">Aucune ligne dupliquée détectée.</div>', unsafe_allow_html=True)

        st.markdown("### Aperçu complet du dataset")
        st.dataframe(df, use_container_width=True, height=320)

        # ---------- Filtres ----------
        st.markdown("### Filtres rapides")
        filter_cols = st.columns(4)

        home_options = ["Tous"] + sorted(df["person_home_ownership"].dropna().astype(str).unique().tolist()) if "person_home_ownership" in df.columns else ["Tous"]
        with filter_cols[0]:
            home_filter = st.selectbox("Home Ownership", home_options)

        intent_options = ["Tous"] + sorted(df["loan_intent"].dropna().astype(str).unique().tolist()) if "loan_intent" in df.columns else ["Tous"]
        with filter_cols[1]:
            intent_filter = st.selectbox("Loan Intent", intent_options)

        default_options = ["Tous"] + sorted(df["cb_person_default_on_file"].dropna().astype(str).unique().tolist()) if "cb_person_default_on_file" in df.columns else ["Tous"]
        with filter_cols[2]:
            default_filter = st.selectbox("Default on file", default_options)

        with filter_cols[3]:
            if "person_age" in df.columns:
                age_min, age_max = int(df["person_age"].min()), int(df["person_age"].max())
                age_range = st.slider("Âge", age_min, age_max, (age_min, age_max))
            else:
                age_range = None

        filtered = df.copy()
        if home_filter != "Tous" and "person_home_ownership" in filtered.columns:
            filtered = filtered[filtered["person_home_ownership"].astype(str) == home_filter]
        if intent_filter != "Tous" and "loan_intent" in filtered.columns:
            filtered = filtered[filtered["loan_intent"].astype(str) == intent_filter]
        if default_filter != "Tous" and "cb_person_default_on_file" in filtered.columns:
            filtered = filtered[filtered["cb_person_default_on_file"].astype(str) == default_filter]
        if age_range and "person_age" in filtered.columns:
            filtered = filtered[(filtered["person_age"] >= age_range[0]) & (filtered["person_age"] <= age_range[1])]

        st.info(f"**{len(filtered):,}** lignes après filtrage")

        st.markdown("### Visualisations")
        g1, g2 = st.columns(2)
        with g1:
            if "loan_intent" in filtered.columns:
                fig1 = px.histogram(filtered, x="loan_intent", title="Répartition par Loan Intent",
                                     color_discrete_sequence=["#1769e0"])
                fig1.update_layout(margin=dict(t=50, b=20), height=350)
                st.plotly_chart(fig1, use_container_width=True)
        with g2:
            if "person_home_ownership" in filtered.columns:
                fig2 = px.pie(filtered, names="person_home_ownership", title="Home Ownership",
                              color_discrete_sequence=px.colors.qualitative.Set2)
                fig2.update_layout(margin=dict(t=50, b=20), height=350)
                st.plotly_chart(fig2, use_container_width=True)

        if "person_income" in filtered.columns and "loan_amnt" in filtered.columns:
            fig3 = px.scatter(filtered, x="person_income", y="loan_amnt",
                               color="loan_intent" if "loan_intent" in filtered.columns else None,
                               title="Revenu vs Montant du prêt", opacity=0.6)
            fig3.update_layout(height=400)
            st.plotly_chart(fig3, use_container_width=True)

        # ---------- Prédiction batch (pur Python, vectorisé numpy) ----------
        st.markdown("---")
        if st.button("🚀 Lancer la prédiction batch (pur Python, vectorisé)", type="primary", use_container_width=True):
            validation = validate_dataframe(filtered, model.labels)
            if not validation["compatible"]:
                st.error("Le jeu de données n'est pas compatible avec le modèle.")
                st.json(validation["errors"])
            else:
                with st.spinner("Prédiction en cours..."):
                    try:
                        result = model.predict_batch(filtered)
                        default_count = int(result["prediction"].sum())
                        default_rate = float(result["prediction"].mean()) if len(result) else 0.0
                        st.success(f"Terminé – {len(result):,} lignes analysées")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Défauts prédits", default_count)
                        m2.metric("Taux de défaut", f"{default_rate:.2%}")
                        m3.metric("Lignes", f"{len(result):,}")

                        st.markdown("### Résultats complets")
                        st.dataframe(result, use_container_width=True)

                        csv_bytes = result.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇️ Télécharger les résultats complets (CSV)",
                            data=csv_bytes,
                            file_name="predictions_credit_risk.csv",
                            mime="text/csv",
                        )
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Erreur de prédiction : {exc}")

# ---------------------------------------------------------------------------
# 7. PAGE — Prédiction individuelle
# ---------------------------------------------------------------------------
elif page == "🎯 Prédiction individuelle":
    st.subheader("Prédiction pour un individu")
    st.markdown(
        '<p class="small-note">Remplissez le formulaire. Le modèle (pur Python, chargé une seule '
        'fois en mémoire) retourne la probabilité de défaut et une jauge visuelle.</p>',
        unsafe_allow_html=True,
    )

    labels = model.labels

    with st.form("individual_form"):
        col1, col2 = st.columns(2)

        with col1:
            person_age = st.number_input("Âge", min_value=18, max_value=100, value=35)
            person_income = st.number_input("Revenu annuel ($)", min_value=0, value=65000, step=1000)
            person_emp_length = st.number_input("Ancienneté emploi (années)", min_value=0.0, value=5.0, step=0.5)
            loan_amnt = st.number_input("Montant du prêt ($)", min_value=0, value=12000, step=500)
            loan_int_rate = st.number_input("Taux d'intérêt (%)", min_value=0.0, value=11.5, step=0.1)

        with col2:
            person_home_ownership = st.selectbox("Type de logement", labels["person_home_ownership"])
            loan_intent = st.selectbox("Objet du prêt", labels["loan_intent"])
            cb_person_default_on_file = st.selectbox("Défaut antérieur (fichier crédit)", labels["cb_person_default_on_file"])
            loan_percent_income = st.number_input("Ratio prêt / revenu", min_value=0.0, max_value=1.0, value=0.18, step=0.01)
            cb_person_cred_hist_length = st.number_input("Longueur historique crédit (années)", min_value=0, value=8)

        submitted = st.form_submit_button("Obtenir la prédiction", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "person_age": person_age, "person_income": person_income,
            "person_home_ownership": person_home_ownership, "person_emp_length": person_emp_length,
            "loan_intent": loan_intent, "loan_amnt": loan_amnt, "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
        }

        with st.spinner("Calcul du modèle..."):
            try:
                result = model.predict_one(payload)
                proba = result["probability_default"]
                risk = result["risk_level"]

                st.markdown("---")
                c1, c2 = st.columns([1.2, 1])
                with c1:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=proba * 100,
                        number={"suffix": "%", "font": {"size": 42, "color": "#0b2f6b"}},
                        title={"text": "Probabilité de défaut", "font": {"size": 18, "color": "#334155"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickwidth": 1},
                            "bar": {"color": "#1769e0"},
                            "bgcolor": "white",
                            "borderwidth": 2,
                            "bordercolor": "#e2e8f0",
                            "steps": [
                                {"range": [0, 30], "color": "#d1fae5"},
                                {"range": [30, 60], "color": "#fef3c7"},
                                {"range": [60, 100], "color": "#fee2e2"},
                            ],
                            "threshold": {"line": {"color": "#dc2626", "width": 4}, "thickness": 0.8,
                                          "value": proba * 100},
                        },
                    ))
                    fig.update_layout(margin=dict(l=20, r=20, t=60, b=20), height=280,
                                       paper_bgcolor="rgba(0,0,0,0)", font={"color": "#0f172a"})
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    st.markdown("### Résultat")
                    if risk == "Faible":
                        st.markdown(f'<div class="ok">Risque : <b>{risk}</b></div>', unsafe_allow_html=True)
                    elif risk == "Modéré":
                        st.warning(f"Risque : **{risk}**")
                    else:
                        st.markdown(f'<div class="bad">Risque : <b>{risk}</b></div>', unsafe_allow_html=True)

                    st.metric("Probabilité de défaut", f"{proba:.2%}")
                    st.metric("Classe prédite", "Défaut" if result["prediction"] == 1 else "Non-défaut")
                    st.info(result["message"])
            except Exception as e:  # noqa: BLE001
                st.error(f"Erreur de prédiction : {e}")

# ---------------------------------------------------------------------------
# 8. PAGE — Architecture
# ---------------------------------------------------------------------------
else:
    st.subheader("Architecture")
    st.markdown(f"""
    <div class="card">
        <b>1. Entraînement (R + sparklyr)</b><br>
        Pipeline sauvegardé avec <code>ml_save()</code> — Imputer, StringIndexer x3,
        OneHotEncoder, VectorAssembler, StandardScaler, RandomForestClassifier
        ({model.n_trees} arbres).<br><br>
        <b>2. Portage pur Python (sans Spark ni Java)</b><br>
        - Les paramètres du pipeline (médianes de l'imputer, catégories des
          StringIndexer, écarts-types du scaler, structure des {model.n_trees} arbres)
          ont été extraits une seule fois du modèle Spark ML et stockés dans
          <code>model/model_credit.pkl</code> (numpy/pickle).<br>
        - <code>credit_model.py</code> réimplémente chaque étape avec pandas/numpy et
          évalue les arbres de façon vectorisée (aucune boucle Python par ligne).<br>
        - Les prédictions ont été validées bit-à-bit contre le vrai modèle Spark
          (écart maximal : ~2×10⁻¹⁶, erreur d'arrondi flottant).<br><br>
        <b>3. Déploiement Streamlit Community Cloud</b><br>
        - Plus de <code>packages.txt</code> ni de JDK : l'application démarre
          instantanément, sans JVM.<br>
        - Dépendances réduites à <code>streamlit</code>, <code>pandas</code>,
          <code>numpy</code>, <code>plotly</code>.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Diagnostic")
    diag_cols = st.columns(3)
    with diag_cols[0]:
        st.metric("Modèle chargé", "Oui" if MODEL_OK else "Non")
    with diag_cols[1]:
        st.metric("Nombre d'arbres", model.n_trees)
    with diag_cols[2]:
        st.metric("Nombre de features", model.b["num_features"])

    with st.expander("Catégories apprises par le modèle"):
        for col in CATEGORICAL_COLUMNS:
            st.write(f"**{col}** :", model.labels[col])
