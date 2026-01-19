import pandas as pd
import shap

#SHAP provides a valuation driver fingerprint of each intrinsic feature for each firm
def shap_scores(model, X):
    explainer = shap.TreeExplainer(model.named_steps["gb"])  #stores model, computes reference distribution of SHAP w/ X)
    shap_values = explainer(X) #evaluates shap for each row of X

    shap_df = pd.DataFrame(shap_values.values, columns=X.columns, index=X.index)
    return shap_df

def shap_fingerprints(sector_groups, models, train):
    shap_vectors = []

    #Creating datafram that contains all firms and SHAP values for each feature
    for sector in sector_groups.keys():
        if sector not in models:
            continue

        Xb = train[sector]
        shap_df = shap_scores(models[sector], Xb)
        shap_df["ticker"] = sector_groups[sector]['ticker']
        shap_df['sector'] = sector
        shap_df['evebitda'] = sector_groups[sector]['evebitda']
        shap_vectors.append(shap_df)

    shap_all = pd.concat(shap_vectors, ignore_index=True)
    return shap_all