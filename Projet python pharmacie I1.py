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
        elif jours_restants
