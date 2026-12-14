"""
Application Streamlit — Prédiction de l'état d'un portable
Interface modernisée (thème personnalisé, illustrations, cartes de résultat).

Lancement en local :  streamlit run app.py
Fichiers requis dans le même dossier :
    encoders.joblib, uniques.joblib, scaler.joblib, xgb_model.joblib
"""

import base64

import numpy as np
import pandas as pd
import joblib as jb
import streamlit as st


# =====================================================================
# Configuration de la page
# =====================================================================
st.set_page_config(
    page_title="PhoneScan · Prédiction de l'état d'un portable",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================================
# Illustrations (SVG intégrés : aucune image externe à télécharger)
# =====================================================================
def svg_to_img(svg: str, width: str = "100%", extra_style: str = "") -> str:
    """Convertit un SVG en balise <img> encodée en base64."""
    b64 = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    return (
        f'<img src="data:image/svg+xml;base64,{b64}" '
        f'style="width:{width};{extra_style}" />'
    )


HERO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 300">
  <defs>
    <linearGradient id="scr" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#6366f1"/>
    </linearGradient>
    <linearGradient id="body" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#e2e8f0"/>
    </linearGradient>
  </defs>
  <circle cx="320" cy="70" r="55" fill="#ffffff" opacity="0.12"/>
  <circle cx="70" cy="230" r="40" fill="#ffffff" opacity="0.10"/>
  <!-- Ordinateur portable -->
  <rect x="70" y="60" width="230" height="150" rx="12" fill="url(#body)"/>
  <rect x="82" y="72" width="206" height="126" rx="6" fill="url(#scr)"/>
  <rect x="98" y="92" width="90" height="10" rx="5" fill="#ffffff" opacity="0.9"/>
  <rect x="98" y="112" width="140" height="8" rx="4" fill="#ffffff" opacity="0.55"/>
  <rect x="98" y="128" width="120" height="8" rx="4" fill="#ffffff" opacity="0.55"/>
  <rect x="98" y="150" width="30" height="34" rx="4" fill="#ffffff" opacity="0.85"/>
  <rect x="136" y="160" width="30" height="24" rx="4" fill="#ffffff" opacity="0.7"/>
  <rect x="174" y="140" width="30" height="44" rx="4" fill="#ffffff" opacity="0.95"/>
  <rect x="212" y="166" width="30" height="18" rx="4" fill="#ffffff" opacity="0.6"/>
  <path d="M50 210 h270 l-14 22 h-242 z" fill="#f1f5f9"/>
  <rect x="160" y="212" width="50" height="6" rx="3" fill="#cbd5e1"/>
  <!-- Smartphone -->
  <rect x="300" y="110" width="78" height="140" rx="14" fill="#0f172a"/>
  <rect x="307" y="122" width="64" height="112" rx="6" fill="#f8fafc"/>
  <circle cx="339" cy="178" r="22" fill="none" stroke="#10b981" stroke-width="5"/>
  <path d="M328 178 l8 8 l15 -16" fill="none" stroke="#10b981" stroke-width="5"
        stroke-linecap="round" stroke-linejoin="round"/>
  <rect x="329" y="114" width="20" height="4" rx="2" fill="#334155"/>
  <!-- Étincelles -->
  <path d="M60 80 l4 10 l10 4 l-10 4 l-4 10 l-4 -10 l-10 -4 l10 -4 z" fill="#fde68a"/>
  <path d="M370 60 l3 7 l7 3 l-7 3 l-3 7 l-3 -7 l-7 -3 l7 -3 z" fill="#fde68a"/>
</svg>
"""

CSV_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 160">
  <rect x="40" y="20" width="110" height="130" rx="10" fill="#e0e7ff"/>
  <rect x="55" y="10" width="110" height="130" rx="10" fill="#ffffff" stroke="#6366f1" stroke-width="3"/>
  <rect x="70" y="30" width="80" height="12" rx="3" fill="#6366f1"/>
  <g fill="#c7d2fe">
    <rect x="70" y="52" width="24" height="9" rx="2"/><rect x="98" y="52" width="24" height="9" rx="2"/><rect x="126" y="52" width="24" height="9" rx="2"/>
    <rect x="70" y="67" width="24" height="9" rx="2"/><rect x="98" y="67" width="24" height="9" rx="2"/><rect x="126" y="67" width="24" height="9" rx="2"/>
    <rect x="70" y="82" width="24" height="9" rx="2"/><rect x="98" y="82" width="24" height="9" rx="2"/><rect x="126" y="82" width="24" height="9" rx="2"/>
    <rect x="70" y="97" width="24" height="9" rx="2"/><rect x="98" y="97" width="24" height="9" rx="2"/><rect x="126" y="97" width="24" height="9" rx="2"/>
  </g>
  <circle cx="155" cy="125" r="24" fill="#10b981"/>
  <path d="M155 112 v22 M145 125 l10 10 l10 -10" stroke="#fff" stroke-width="5"
        fill="none" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

EMPTY_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 140">
  <circle cx="100" cy="70" r="58" fill="#eef2ff"/>
  <rect x="62" y="40" width="76" height="52" rx="6" fill="#ffffff" stroke="#a5b4fc" stroke-width="3"/>
  <rect x="70" y="48" width="60" height="36" rx="3" fill="#e0e7ff"/>
  <path d="M52 92 h96 l-6 10 h-84 z" fill="#c7d2fe"/>
  <text x="100" y="73" text-anchor="middle" font-family="Arial" font-size="22"
        font-weight="bold" fill="#6366f1">?</text>
</svg>
"""


# =====================================================================
# Style (CSS personnalisé)
# =====================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, .stTextInput, .stNumberInput, .stSelectbox {
    font-family: 'Poppins', sans-serif;
}
.stApp { background: linear-gradient(180deg, #f5f7ff 0%, #eef2ff 100%); }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 1150px; }

/* --- Bandeau d'accueil --- */
.hero {
    background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #06b6d4 100%);
    border-radius: 24px; padding: 2.2rem 2.4rem; color: #fff;
    box-shadow: 0 18px 40px -12px rgba(79, 70, 229, .45);
    display: flex; align-items: center; gap: 2rem; margin-bottom: 1.6rem;
}
.hero-text { flex: 1.3; }
.hero-img  { flex: 1; text-align: center; }
.hero .badge {
    display: inline-block; background: rgba(255,255,255,.18);
    padding: .3rem .9rem; border-radius: 999px; font-size: .8rem;
    letter-spacing: .5px; margin-bottom: .8rem;
}
.hero h1 { color: #fff; font-size: 2.3rem; font-weight: 700; margin: 0 0 .6rem 0; line-height: 1.15; }
.hero p  { color: rgba(255,255,255,.9); font-size: 1rem; margin: 0; }
.hero .chips { margin-top: 1.1rem; display: flex; flex-wrap: wrap; gap: .5rem; }
.hero .chip {
    background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.3);
    padding: .25rem .75rem; border-radius: 10px; font-size: .82rem;
}

/* --- Cartes --- */
.card {
    background: #fff; border-radius: 20px; padding: 1.4rem 1.6rem;
    box-shadow: 0 6px 24px -8px rgba(30, 41, 59, .12);
    border: 1px solid #eef0f6; margin-bottom: 1rem;
}
.card h3 { margin: 0 0 .3rem 0; font-size: 1.15rem; color: #1e1b4b; }
.card .muted { color: #64748b; font-size: .9rem; }

.stat {
    background: #fff; border-radius: 16px; padding: 1rem 1.2rem;
    border: 1px solid #eef0f6; box-shadow: 0 4px 16px -8px rgba(30,41,59,.12);
}
.stat .lbl { color: #64748b; font-size: .8rem; text-transform: uppercase; letter-spacing: .6px; }
.stat .val { color: #1e1b4b; font-size: 1.6rem; font-weight: 700; }

/* --- Carte résultat --- */
.result {
    border-radius: 22px; padding: 1.8rem; text-align: center; color: #fff;
    box-shadow: 0 16px 36px -14px rgba(0,0,0,.35);
    animation: pop .45s ease-out;
}
.result .emoji { font-size: 3.2rem; line-height: 1; }
.result .lbl   { opacity: .85; font-size: .85rem; text-transform: uppercase; letter-spacing: 1px; margin-top: .6rem; }
.result .val   { font-size: 2rem; font-weight: 700; margin-top: .2rem; }
@keyframes pop { 0% {transform: scale(.92); opacity: 0;} 100% {transform: scale(1); opacity: 1;} }

.recap { display: grid; grid-template-columns: 1fr 1fr; gap: .5rem; margin-top: 1rem; }
.recap div {
    background: #f8fafc; border-radius: 12px; padding: .55rem .8rem;
    font-size: .85rem; color: #334155; border: 1px solid #eef0f6;
}
.recap b { color: #1e1b4b; }

/* --- Onglets --- */
.stTabs [data-baseweb="tab-list"] {
    gap: .5rem; background: #fff; padding: .4rem; border-radius: 14px;
    box-shadow: 0 4px 16px -8px rgba(30,41,59,.15); width: fit-content;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px; padding: .55rem 1.3rem; font-weight: 500; color: #475569;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(120deg, #4f46e5, #7c3aed); color: #fff !important;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* --- Boutons --- */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    border-radius: 12px; padding: .65rem 1.4rem; font-weight: 600;
    border: none; transition: transform .15s ease, box-shadow .15s ease;
}
.stFormSubmitButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
    background: linear-gradient(120deg, #4f46e5, #7c3aed);
    box-shadow: 0 8px 20px -8px rgba(79,70,229,.6);
}
.stFormSubmitButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); }

/* --- Formulaire & champs --- */
[data-testid="stForm"] { background: #fff; border-radius: 20px; border: 1px solid #eef0f6;
    box-shadow: 0 6px 24px -8px rgba(30,41,59,.12); padding: 1.4rem 1.6rem; }
[data-testid="stFileUploader"] section {
    border: 2px dashed #a5b4fc; border-radius: 16px; background: #f8faff;
}

/* --- Barre latérale --- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%); }
[data-testid="stSidebar"] * { color: #e0e7ff !important; }
.side-logo { font-size: 1.5rem; font-weight: 700; margin-bottom: .2rem; }
.side-item {
    background: rgba(255,255,255,.07); border-radius: 12px; padding: .7rem .9rem;
    margin-bottom: .55rem; font-size: .88rem;
}

.footer { text-align: center; color: #94a3b8; font-size: .8rem; margin-top: 2.5rem; }

@media (max-width: 800px) {
    .hero { flex-direction: column; padding: 1.6rem; }
    .hero h1 { font-size: 1.7rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================================
# Chargement des artefacts (mis en cache : chargés une seule fois)
# =====================================================================
@st.cache_resource
def load_artifacts():
    encoders = jb.load("encoders.joblib")   # encodeurs (adresse, marque)
    uniques = jb.load("uniques.joblib")     # valeurs uniques
    scaler = jb.load("scaler.joblib")       # normaliseur
    xgb = jb.load("xgb_model.joblib")       # modèle
    return encoders, uniques, scaler, xgb


encoders, uniques, scaler, xgb = load_artifacts()
clasnames = uniques[2]  # noms des classes


# =====================================================================
# Fonctions de prédiction (logique d'origine inchangée)
# =====================================================================
def Pred_func(prix, adresse, marque, dim_ecr, ram, stockage):
    adresse = encoders[0].transform([adresse])[0]
    marque = encoders[1].transform([marque])[0]
    x_new = np.array([prix, adresse, marque, dim_ecr, ram, stockage]).reshape(1, -1)
    x_new = scaler.transform(x_new)
    y_pred = xgb.predict(x_new)
    return clasnames[y_pred[0]]


def Pred_func_csv(file):
    df = pd.read_csv(file)
    predictions = []
    for row in df.iloc[:, :].values:
        predictions.append(Pred_func(row[0], row[1], row[2], row[3], row[4], row[5]))
    df["etat"] = predictions
    return df


# =====================================================================
# Utilitaires d'affichage
# =====================================================================
def style_etat(etat: str):
    """Couleur et emoji selon l'état prédit."""
    e = str(etat).lower()
    if "neuf" in e or "new" in e:
        return "✨", "linear-gradient(135deg, #10b981, #059669)"
    if "recond" in e or "refurb" in e:
        return "🔧", "linear-gradient(135deg, #0ea5e9, #6366f1)"
    if "occas" in e or "used" in e or "seconde" in e:
        return "♻️", "linear-gradient(135deg, #f59e0b, #ea580c)"
    if "abîm" in e or "abim" in e or "panne" in e or "cass" in e:
        return "⚠️", "linear-gradient(135deg, #ef4444, #b91c1c)"
    return "📱", "linear-gradient(135deg, #6366f1, #7c3aed)"


def stat_card(label, value):
    st.markdown(
        f'<div class="stat"><div class="lbl">{label}</div><div class="val">{value}</div></div>',
        unsafe_allow_html=True,
    )


# =====================================================================
# Barre latérale
# =====================================================================
with st.sidebar:
    st.markdown('<div class="side-logo">📱 PhoneScan</div>', unsafe_allow_html=True)
    st.caption("Estimation intelligente de l'état d'un portable")
    st.markdown("---")
    st.markdown("**Comment ça marche ?**")
    st.markdown(
        """
<div class="side-item">1️⃣ Renseignez les caractéristiques de l'appareil</div>
<div class="side-item">2️⃣ Le modèle XGBoost analyse les données</div>
<div class="side-item">3️⃣ Obtenez l'état estimé instantanément</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**États possibles**")
    for c in clasnames:
        emo, _ = style_etat(c)
        st.markdown(f'<div class="side-item">{emo} {c}</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Modèle : XGBoost · Données normalisées")


# =====================================================================
# Bandeau d'accueil
# =====================================================================
st.markdown(
    f"""
<div class="hero">
  <div class="hero-text">
    <span class="badge">🤖 MACHINE LEARNING</span>
    <h1>Prédisez l'état d'un portable en un clic</h1>
    <p>À partir du prix, de l'adresse, de la marque, de la taille de l'écran,
    de la RAM et du stockage, notre modèle estime l'état de l'appareil.</p>
    <div class="chips">
      <span class="chip">💰 Prix</span><span class="chip">📍 Adresse</span>
      <span class="chip">🏷️ Marque</span><span class="chip">🖥️ Écran</span>
      <span class="chip">⚡ RAM</span><span class="chip">💾 Stockage</span>
    </div>
  </div>
  <div class="hero-img">{svg_to_img(HERO_SVG, "100%", "max-width:360px;")}</div>
</div>
""",
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
with c1:
    stat_card("Marques disponibles", len(uniques[1]))
with c2:
    stat_card("Localités couvertes", len(uniques[0]))
with c3:
    stat_card("États prédits", len(clasnames))

st.write("")

onglet1, onglet2 = st.tabs(["🔍  Prédiction simple", "📂  Prédiction multiple"])


# =====================================================================
# Onglet 1 — Prédiction simple
# =====================================================================
with onglet1:
    gauche, droite = st.columns([1.5, 1], gap="large")

    with gauche:
        st.markdown("#### Caractéristiques de l'appareil")
        with st.form("formulaire_simple"):
            col1, col2 = st.columns(2)
            with col1:
                prix = st.number_input("💰 Prix", value=0.0, min_value=0.0,
                                       step=1000.0, format="%.2f")
                adresse = st.selectbox("📍 Adresse", options=list(uniques[0]))
                marque = st.selectbox("🏷️ Marque", options=list(uniques[1]))
            with col2:
                dim_ecr = st.number_input("🖥️ Dimension écran (pouces)", value=0.0,
                                          min_value=0.0, step=0.1, format="%.2f")
                ram = st.number_input("⚡ RAM (Go)", value=0.0, min_value=0.0,
                                      step=1.0, format="%.2f")
                stockage = st.number_input("💾 Stockage (Go)", value=0.0, min_value=0.0,
                                           step=1.0, format="%.2f")
            soumettre = st.form_submit_button("🚀  Lancer la prédiction",
                                              type="primary", use_container_width=True)

    with droite:
        st.markdown("#### Résultat")
        if soumettre:
            try:
                with st.spinner("Analyse en cours…"):
                    resultat = Pred_func(prix, adresse, marque, dim_ecr, ram, stockage)
                emo, grad = style_etat(resultat)
                st.markdown(
                    f"""
<div class="result" style="background:{grad};">
  <div class="emoji">{emo}</div>
  <div class="lbl">État estimé</div>
  <div class="val">{resultat}</div>
</div>
<div class="card" style="margin-top:1rem;">
  <h3>Récapitulatif</h3>
  <div class="recap">
    <div>💰 <b>Prix</b><br>{prix:,.0f}</div>
    <div>📍 <b>Adresse</b><br>{adresse}</div>
    <div>🏷️ <b>Marque</b><br>{marque}</div>
    <div>🖥️ <b>Écran</b><br>{dim_ecr:g}"</div>
    <div>⚡ <b>RAM</b><br>{ram:g} Go</div>
    <div>💾 <b>Stockage</b><br>{stockage:g} Go</div>
  </div>
</div>
""".replace(",", " "),
                    unsafe_allow_html=True,
                )
                st.balloons()
            except Exception as e:
                st.error(f"Erreur lors de la prédiction : {e}")
        else:
            st.markdown(
                f"""
<div class="card" style="text-align:center;">
  {svg_to_img(EMPTY_SVG, "70%")}
  <h3 style="margin-top:.6rem;">En attente de données</h3>
  <p class="muted">Remplissez le formulaire puis cliquez sur
  <b>Lancer la prédiction</b> pour voir l'état estimé ici.</p>
</div>
""",
                unsafe_allow_html=True,
            )


# =====================================================================
# Onglet 2 — Prédiction multiple
# =====================================================================
with onglet2:
    gauche, droite = st.columns([1, 1.6], gap="large")

    with gauche:
        st.markdown(
            f"""
<div class="card" style="text-align:center;">
  {svg_to_img(CSV_SVG, "60%")}
  <h3 style="margin-top:.4rem;">Analyse par lot</h3>
  <p class="muted">Importez un fichier CSV contenant plusieurs appareils,
  dans cet ordre de colonnes :</p>
  <p style="font-size:.85rem; color:#4f46e5; font-weight:600;">
  prix · adresse · marque · dimension écran · RAM · stockage</p>
</div>
""",
            unsafe_allow_html=True,
        )
        # Modèle de fichier CSV à télécharger
        modele = pd.DataFrame(
            [[150000, uniques[0][0], uniques[1][0], 15.6, 8, 256]],
            columns=["prix", "adresse", "marque", "dimension_ecran", "ram", "stockage"],
        )
        st.download_button(
            "📄 Télécharger un modèle de CSV",
            data=modele.to_csv(index=False).encode("utf-8"),
            file_name="modele_portables.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with droite:
        fichier = st.file_uploader("Importer un fichier CSV", type=["csv"])

        if fichier is not None:
            try:
                with st.spinner("Prédictions en cours…"):
                    df_resultat = Pred_func_csv(fichier)

                st.success(f"✅ {len(df_resultat)} prédiction(s) effectuée(s).")

                # Indicateurs par état
                comptes = df_resultat["etat"].value_counts()
                cols = st.columns(min(len(comptes), 4) or 1)
                for i, (etat, n) in enumerate(comptes.items()):
                    emo, _ = style_etat(etat)
                    with cols[i % len(cols)]:
                        stat_card(f"{emo} {etat}", n)

                st.write("")
                st.markdown("##### Répartition des états")
                st.bar_chart(comptes, color="#6366f1")

                st.markdown("##### Détail des prédictions")
                st.dataframe(df_resultat, hide_index=True)

                st.download_button(
                    label="⬇️ Télécharger les résultats (CSV)",
                    data=df_resultat.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Erreur lors du traitement du fichier : {e}")
        else:
            st.info("👆 Glissez-déposez votre fichier CSV ci-dessus pour lancer l'analyse.")


# =====================================================================
# Pied de page
# =====================================================================
st.markdown(
    '<div class="footer">PhoneScan · Propulsé par XGBoost & Streamlit</div>',
    unsafe_allow_html=True,
)
