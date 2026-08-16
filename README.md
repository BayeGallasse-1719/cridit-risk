# Déploiement Credit Risk — Streamlit pur Python (sans Spark, sans Docker)

Architecture simplifiée :

```
R + sparklyr  →  model_credit/ (Spark ML)  →  extraction unique des paramètres
              →  model/model_credit.pkl (numpy/pickle)  →  Streamlit (pur Python)
```

Ce dossier ne contient **ni PySpark, ni Java, ni Docker**. Le pipeline Spark ML
d'origine (Imputer, StringIndexer x3, OneHotEncoder, VectorAssembler,
StandardScaler, RandomForestClassifier à 100 arbres) a été extrait une bonne
fois pour toutes et réimplémenté en pandas/numpy dans `credit_model.py`. Les
prédictions ont été vérifiées bit-à-bit contre le vrai modèle Spark (écart
maximal observé ≈ 2×10⁻¹⁶, c'est-à-dire l'erreur d'arrondi flottant standard).

## Contenu du dossier

```
├── app.py                  # Application Streamlit (UI + logique)
├── credit_model.py         # Moteur de scoring pur Python (remplace PySpark)
├── model/
│   └── model_credit.pkl    # Paramètres du pipeline extraits du modèle Spark ML
├── data/
│   └── credit_risk_dataset.csv  # Dataset par défaut
├── requirements.txt        # streamlit, pandas, numpy, plotly (rien d'autre)
├── runtime.txt              # Version Python pour Streamlit Cloud
└── .streamlit/config.toml  # Thème et options serveur
```

## Déployer sur Streamlit Community Cloud

1. Poussez le **contenu de ce dossier** à la racine d'un dépôt GitHub.
2. Sur [share.streamlit.io](https://share.streamlit.io), créez une nouvelle
   application en pointant vers `app.py`.
3. Streamlit Cloud installe uniquement `requirements.txt` (aucun paquet
   système, aucun JDK) : le premier démarrage est quasi instantané.

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Fonctionnalités

- **Tableau de bord** : vue d'ensemble du moteur de scoring.
- **Explorer un dataset** : dataset par défaut (`data/credit_risk_dataset.csv`)
  ou upload d'un CSV personnalisé, avec :
  - un bouton **« Analyser la qualité du dataset »** qui affiche le nombre de
    lignes, de colonnes, de valeurs manquantes (au total et par colonne) et
    de lignes dupliquées ;
  - un aperçu complet et filtrable du dataset ;
  - des visualisations (répartition par intention de prêt, type de logement,
    revenu vs montant du prêt) ;
  - une prédiction batch instantanée (vectorisée numpy), avec tableau de
    résultats complet et export CSV.
- **Prédiction individuelle** : formulaire + jauge de risque en temps réel.
- **Architecture** : détail du portage pur Python et diagnostic du modèle.

## Colonnes attendues pour un CSV personnalisé

```
person_age, person_income, person_home_ownership, person_emp_length,
loan_intent, loan_amnt, loan_int_rate, loan_percent_income,
cb_person_default_on_file, cb_person_cred_hist_length
```
