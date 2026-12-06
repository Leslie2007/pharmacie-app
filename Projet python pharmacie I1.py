# IMPORTATION DE NUMPY ET PANDAS
import numpy as np
import pandas as pd
import streamlit as st


#donnée entrées par le gérant (les dates de péremption sont des EXEMPLES : à remplacer par les vraies)
donnees_de_la_semaine = pd.DataFrame(
    [
        {
            "produit": "DOLIPRANE 500mg",
            "prix_achat": 700,
            "prix_vente": 1130,
            "stock_depart": 700,
            "ventes": 210,
            "stock_reel": 480,
            "date_peremption": "2027-08-31",
        },
        {
            "produit": "DOLIPRANE 1000mg",
            "prix_achat": 800,
            "prix_vente": 1180,
            "stock_depart": 500,
            "ventes": 100,
            "stock_reel": 390,
            "date_peremption": "2026-12-28",
        },
        {
            "produit": "C-CAL",
            "prix_achat": 1200,
            "prix_vente": 1800,
            "stock_depart": 700,
            "ventes": 20,
            "stock_reel": 679,
            "date_peremption": "2027-03-15",
        },
        {
            "produit": "MAG2",
            "prix_achat": 3500,
            "prix_vente": 4600,
            "stock_depart": 200,
            "ventes": 93,
            "stock_reel": 107,
            "date_peremption": "2026-12-20",
        },
        {
            "produit": "RAPIDEX",
            "prix_achat": 3000,
            "prix_vente": 3200,
            "stock_depart": 56,
            "ventes": 23,
            "stock_reel": 33,
            "date_peremption": "2027-06-30",
        },
        {
            "produit": "SPASFON",
            "prix_achat": 2100,
            "prix_vente": 2250,
            "stock_depart": 63,
            "ventes": 15,
            "stock_reel": 10,
            "date_peremption": "2026-11-30",
        },
    ]
)


def calcule_marge(df):
    #cette fonction permet de determiner le benefice de la pharmacie sur chaque produit
    df_traite = df.copy()
    #calcule la marge obtenue
    df_traite["marge"] = ((df_traite["prix_vente"] - df_traite["prix_achat"]) / df_traite["prix_vente"]) * 100
    #retourne la marge
    return df_traite


def mettre_a_jour_stocks(df_donnees):
    #fais une copie des données
    df = df_donnees.copy()
    #calcule du stock théorique ainsi que de l'ecart de l'inventaire
    df["stock_theorique"] = df["stock_depart"] - df["ventes"]
    df["ecart_inventaire"] = df["stock_theorique"] - df["stock_reel"]
    return df


def ajouter_medicament(df, produit, prix_achat, prix_vente, stock_depart, ventes, stock_reel, date_peremption):
    #ajoute un nouveau médicament (refuse un nom vide ou un médicament déjà existant)
    produit = produit.strip()
    if produit == "" or produit.lower() in df["produit"].str.lower().values:
        return df, False
    nouveau = pd.DataFrame(
        [{"produit": produit, "prix_achat": prix_achat, "prix_vente": prix_vente,
          "stock_depart": stock_depart, "ventes": ventes, "stock_reel": stock_reel,
          "date_peremption": date_peremption}]
    )
    return pd.concat([df, nouveau], ignore_index=True), True


def supprimer_medicament(df, produit):
    #retire le médicament qui porte ce nom
    return df[df["produit"] != produit].reset_index(drop=True)


def modifier_stock(df, produit, stock_depart, ventes, stock_reel):
    #modifie le stock de départ, les ventes et le stock réel d'un médicament
    df_modifie = df.copy()
    masque = df_modifie["produit"] == produit
    df_modifie.loc[masque, "stock_depart"] = stock_depart
    df_modifie.loc[masque, "ventes"] = ventes
    df_modifie.loc[masque, "stock_reel"] = stock_reel
    return df_modifie


class DetecteurAnomalies:
    def __init__(self, seuil_zscore=2.0, seuil_reapprovisionnement=50.0, seuil_marge=25.0):
        #initialise le zscore, le seuil de reapprovisionnement, le seuil de marge et les statistiques d'une semaine normale
        self.seuil_zscore = seuil_zscore
        self.seuil_reapprovisionnement = seuil_reapprovisionnement
        self.seuil_marge = seuil_marge
        self.stats_normales = {}

    def entrainer(self, df_historique):
        # attribuer à la liste metrique la marge faite, les ventes et l'ecart d'inventaire
        metrique = ["marge", "ventes", "ecart_inventaire"]
        # determiner la moyenne et l'ecart type historique
        for colonne in metrique:
            self.stats_normales[colonne] = {
                "moyenne": df_historique[colonne].mean(),
                "ecart_type": df_historique[colonne].std(),
            }

    def _zscore(self, valeur, colonne):
        # calcule le zscore d'une valeur par rapport à l'historique (0 si l'ecart type est nul)
        stats = self.stats_normales[colonne]
        if stats["ecart_type"] > 0:
            return (valeur - stats["moyenne"]) / stats["ecart_type"]
        return 0

    def analyser_donnees(self, df_donnees):
        # initialiser les differents types d'alertes
        alertes_stock = []
        alertes_marge = []
        alertes_ventes = []
        alertes_inventaire = []

        for index, row in df_donnees.iterrows():
            produit = row["produit"]

            # ALERTES EN CAS DE FAIBLES STOCK
            stock_restant = int(row["stock_reel"])
            if stock_restant < self.seuil_reapprovisionnement:
                alertes_stock.append(f"[{produit}]:plus que {stock_restant} unité(s) en réserve! Passer commande.")

            # ALERTES EN CAS DE MARGE TROP FAIBLE
            if row["marge"] < self.seuil_marge:
                alertes_marge.append(f"[{produit}] Marge anormalement basse ({row['marge']:.1f}%). Erreur de prix possible ?")

            # ALERTES EN CAS DE MAUVAIS INVENTAIRE (dans les deux sens : perte ou surplus)
            z_inventaire = self._zscore(row["ecart_inventaire"], "ecart_inventaire")
            if abs(z_inventaire) > self.seuil_zscore:
                alertes_inventaire.append(f"[{produit}] Ecart d'inventaire important (Théorique: {int(row['stock_theorique'])}, Réel:{int(row['stock_reel'])}). Vol, casse ou erreur de saisie ?")

            #ALERTES EN CAS DE VENTES PLUS ELEVEE QUE LA NORMALE
            z_ventes = self._zscore(row["ventes"], "ventes")
            if z_ventes > self.seuil_zscore:
                alertes_ventes.append(f"[{produit}] Ventes très élevées ({int(row['ventes'])} unités). Le médicament sort plus que d'ordinaire!")

        #RETOUR DES DIFFERENTS ALERTES
        return {"STOCK FAIBLE": alertes_stock,
                "MARGE BASSE": alertes_marge,
                "ANOMALIES INVENTAIRE": alertes_inventaire,
                "ANOMALIES VENTES": alertes_ventes}


def alertes_peremption(df, jours_avant=30, aujourdhui=None):
    #alertes sur les médicaments déjà périmés ou qui se périment dans le mois (30 jours par défaut)
    if aujourdhui is None:
        aujourdhui = pd.Timestamp.today().normalize()
    alertes = {"DEJA PERIMES": [], "PEREMPTION DANS LE MOIS": []}
    for index, row in df.iterrows():
        date_peremption = pd.to_datetime(row["date_peremption"])
        jours_restants = (date_peremption - aujourdhui).days
        if jours_restants < 0:
            alertes["DEJA PERIMES"].append(
                f"[{row['produit']}] Périmé depuis {-jours_restants} jour(s) ({date_peremption:%d/%m/%Y}). Retirer du stock !"
            )
        elif jours_restants <= jours_avant:
            alertes["PEREMPTION DANS LE MOIS"].append(
                f"[{row['produit']}] Se périme dans {jours_restants} jour(s) ({date_peremption:%d/%m/%Y})."
            )
    return alertes


#donnée des employés entrées par le gérant (EXEMPLE : à remplacer par les vrais employés)
employes_initiaux = pd.DataFrame(
    [
        {"nom": "EMPLOYE 1", "poste": "Pharmacien", "salaire": 450000, "heures_semaine": 40, "ventes_semaine": 520000},
        {"nom": "EMPLOYE 2", "poste": "Vendeur", "salaire": 180000, "heures_semaine": 45, "ventes_semaine": 380000},
        {"nom": "EMPLOYE 3", "poste": "Vendeur", "salaire": 180000, "heures_semaine": 50, "ventes_semaine": 150000},
        {"nom": "EMPLOYE 4", "poste": "Magasinier", "salaire": 150000, "heures_semaine": 40, "ventes_semaine": 0},
    ]
)


def ajouter_employe(df, nom, poste, salaire, heures_semaine, ventes_semaine):
    #ajoute un employé (refuse un nom vide ou un nom déjà existant)
    nom = nom.strip().upper()
    if nom == "" or nom in df["nom"].values:
        return df, False
    nouveau = pd.DataFrame(
        [{"nom": nom, "poste": poste, "salaire": salaire,
          "heures_semaine": heures_semaine, "ventes_semaine": ventes_semaine}]
    )
    return pd.concat([df, nouveau], ignore_index=True), True


def supprimer_employe(df, nom):
    #supprime l'employé qui porte ce nom
    return df[df["nom"] != nom].reset_index(drop=True)


def calcule_performance(df):
    #calcule les ventes réalisées par heure travaillée pour chaque employé
    df_traite = df.copy()
    df_traite["ventes_par_heure"] = df_traite["ventes_semaine"] / df_traite["heures_semaine"].replace(0, np.nan)
    return df_traite


def alertes_employes(df, seuil_heures=48, seuil_performance=0.5, postes_vente=("Pharmacien", "Vendeur", "Caissier")):
    #alertes sur les employés : trop d'heures travaillées, ou ventes par heure très en dessous de la moyenne
    #(la performance n'est comparée qu'entre les postes qui vendent)
    alertes = {"HEURES ELEVEES": [], "FAIBLE PERFORMANCE": []}
    moyenne = df[df["poste"].isin(postes_vente)]["ventes_par_heure"].mean()
    for index, row in df.iterrows():
        if row["heures_semaine"] > seuil_heures:
            alertes["HEURES ELEVEES"].append(
                f"[{row['nom']}] {int(row['heures_semaine'])} h cette semaine (plus de {seuil_heures} h)."
            )
        if row["poste"] in postes_vente and pd.notna(row["ventes_par_heure"]) and row["ventes_par_heure"] < seuil_performance * moyenne:
            alertes["FAIBLE PERFORMANCE"].append(
                f"[{row['nom']}] Ventes par heure très basses ({row['ventes_par_heure']:.0f} contre {moyenne:.0f} en moyenne)."
            )
    return alertes


# DONNEES HABITUELLES
np.random.seed(42)
ventes_hist = np.random.normal(loc=20, scale=3, size=100).round()
historique = pd.DataFrame(
    {
        "prix_achat": [650] * 100,
        "prix_vente": np.random.choice([1000, 1100, 1200], size=100),
        "stock_depart": [70] * 100,
        "ventes": ventes_hist,
        "stock_reel": 70 - ventes_hist - np.random.normal(1, 0.5, size=100).round(),
    }
)

# DETERMINATION DES DONNEES HABITUELLES
historique = mettre_a_jour_stocks(historique)
historique_calcule = calcule_marge(historique)
detecteur = DetecteurAnomalies(seuil_zscore=2.0)
detecteur.entrainer(historique_calcule)

# GESTION DES MEDICAMENTS (barre latérale) : ajouter, retirer, modifier les stocks
if "medicaments" not in st.session_state:
    st.session_state["medicaments"] = donnees_de_la_semaine

st.sidebar.header("GESTION DES MEDICAMENTS")
onglet_ajout, onglet_retrait, onglet_stock = st.sidebar.tabs(["Ajouter", "Retirer", "Modifier le stock"])

# AJOUT D'UN MEDICAMENT
with onglet_ajout:
    with st.form("form_ajout_medicament"):
        med_nom = st.text_input("Nom du médicament")
        med_prix_achat = st.number_input("Prix d'achat", min_value=0, step=100)
        med_prix_vente = st.number_input("Prix de vente", min_value=0, step=100)
        med_stock_depart = st.number_input("Stock de départ", min_value=0, step=1)
        med_ventes = st.number_input("Ventes de la semaine", min_value=0, step=1)
        med_stock_reel = st.number_input("Stock réel", min_value=0, step=1)
        med_date_peremption = st.date_input("Date de péremption")
        ajoute_med = st.form_submit_button("Ajouter")
        if ajoute_med:
            st.session_state["medicaments"], ok_med = ajouter_medicament(
                st.session_state["medicaments"], med_nom, med_prix_achat, med_prix_vente,
                med_stock_depart, med_ventes, med_stock_reel, med_date_peremption.isoformat()
            )
            if ok_med:
                st.success("Médicament ajouté.")
            else:
                st.error("Nom vide ou médicament déjà existant.")

# RETRAIT D'UN MEDICAMENT
with onglet_retrait:
    if st.session_state["medicaments"].empty:
        st.info("Aucun médicament en stock.")
    else:
        med_a_retirer = st.selectbox("Médicament à retirer", st.session_state["medicaments"]["produit"], key="select_retrait")
        if st.button("Retirer"):
            st.session_state["medicaments"] = supprimer_medicament(st.session_state["medicaments"], med_a_retirer)
            st.rerun()

# MODIFICATION DU STOCK
with onglet_stock:
    if st.session_state["medicaments"].empty:
        st.info("Aucun médicament en stock.")
    else:
        med_a_modifier = st.selectbox("Médicament à modifier", st.session_state["medicaments"]["produit"], key="select_modif_stock")
        ligne = st.session_state["medicaments"].loc[st.session_state["medicaments"]["produit"] == med_a_modifier].iloc[0]
        with st.form("form_modif_stock"):
            nouveau_depart = st.number_input("Stock de départ", min_value=0, step=1, value=int(ligne["stock_depart"]), key=f"depart_{med_a_modifier}")
            nouvelles_ventes = st.number_input("Ventes de la semaine", min_value=0, step=1, value=int(ligne["ventes"]), key=f"ventes_{med_a_modifier}")
            nouveau_reel = st.number_input("Stock réel", min_value=0, step=1, value=int(ligne["stock_reel"]), key=f"reel_{med_a_modifier}")
            modifie_stock = st.form_submit_button("Modifier")
            if modifie_stock:
                st.session_state["medicaments"] = modifier_stock(
                    st.session_state["medicaments"], med_a_modifier, nouveau_depart, nouvelles_ventes, nouveau_reel
                )
                st.success("Stock modifié.")

# DETERMINATION DES DONNEES DE LA SEMAINES
donnees_de_la_semaine = mettre_a_jour_stocks(st.session_state["medicaments"])
donnees_de_la_semaine_calculee = calcule_marge(donnees_de_la_semaine)
alertes_de_la_semaine = detecteur.analyser_donnees(donnees_de_la_semaine_calculee)
#AJOUT DES ALERTES DE PEREMPTION
alertes_de_la_semaine.update(alertes_peremption(donnees_de_la_semaine_calculee))
st.title(" RAPPORT DE LA SEMAINE")
st.subheader("Données analysées")
st.dataframe(donnees_de_la_semaine_calculee)

#COMPARAISONS DES DONNEES HABITUELLES ET DE LA SEMAINES ET MISE EN PLACE DES ALERTES
if any(alertes_de_la_semaine.values()):
    st.subheader("ALERTES DÉTECTÉES")
    for categorie, liste_alertes in alertes_de_la_semaine.items():
        if liste_alertes:
            st.markdown(f"### {categorie}")
            for alerte in liste_alertes:
                st.warning(alerte)
else:
    st.success("Rien à signaler, tout est normal !")


# GESTION DES EMPLOYES
st.header("GESTION DES EMPLOYES")
if "employes" not in st.session_state:
    st.session_state["employes"] = employes_initiaux

# AJOUT D'UN EMPLOYE
with st.form("form_ajout_employe"):
    st.subheader("Ajouter un employé")
    nom = st.text_input("Nom")
    poste = st.selectbox("Poste", ["Pharmacien", "Vendeur", "Magasinier", "Caissier", "Autre"])
    salaire = st.number_input("Salaire", min_value=0, step=10000)
    heures_semaine = st.number_input("Heures travaillées cette semaine", min_value=0, step=1)
    ventes_semaine = st.number_input("Ventes réalisées cette semaine", min_value=0, step=10000)
    ajoute = st.form_submit_button("Ajouter")
    if ajoute:
        st.session_state["employes"], ok = ajouter_employe(
            st.session_state["employes"], nom, poste, salaire, heures_semaine, ventes_semaine
        )
        if ok:
            st.success("Employé ajouté.")
        else:
            st.error("Nom vide ou employé déjà existant.")

# SUPPRESSION D'UN EMPLOYE
if not st.session_state["employes"].empty:
    st.subheader("Supprimer un employé")
    a_supprimer = st.selectbox("Employé", st.session_state["employes"]["nom"])
    if st.button("Supprimer"):
        st.session_state["employes"] = supprimer_employe(st.session_state["employes"], a_supprimer)
        st.rerun()

# AFFICHAGE ET ALERTES DES EMPLOYES
employes_calcules = calcule_performance(st.session_state["employes"])
st.subheader("Employés")
st.dataframe(employes_calcules)

if not employes_calcules.empty:
    alertes_des_employes = alertes_employes(employes_calcules)
    if any(alertes_des_employes.values()):
        st.subheader("ALERTES EMPLOYES")
        for categorie, liste_alertes in alertes_des_employes.items():
            if liste_alertes:
                st.markdown(f"### {categorie}")
                for alerte in liste_alertes:
                    st.warning(alerte)
    else:
        st.success("Aucune alerte sur les employés.")
