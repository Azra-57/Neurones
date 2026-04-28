

import sys, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from NeuralNet import GrandNeuralNet

np.random.seed(42)


# FONCTIONS UTILITAIRES                           ║

def softmax(z, tau=1.0):
    """Softmax avec temperature tau, applique colonne par colonne (axis=0).
    z   : (n_classes, n_instances)  ou  (n_classes, 1)
    tau : temperature > 0
    """
    z_s = z / tau - np.max(z / tau, axis=0, keepdims=True)
    e   = np.exp(z_s)
    return e / e.sum(axis=0, keepdims=True)


def get_proba(nn, X, tau=1.0):
    """Retourne les probabilites softmax en (n_instances, n_classes)."""
    raw = nn.predict(X)          # (n_classes, n_instances)
    return softmax(raw, tau).T   # (n_instances, n_classes)


def kl_divergence(p, q, eps=1e-12):
    """Divergence KL moyenne KL(p || q), p et q : (n_instances, n_classes)."""
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    return np.mean(np.sum(p * np.log(p / q), axis=1))


def bar_proba(ax, probs, labels, title=""):
    bars = ax.bar(labels, probs, color=['steelblue', 'tomato', 'seagreen'])
    ax.set_title(title)
    ax.set_ylim(0, 1.1)
    for bar, val in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.3f}", ha='center', va='bottom', fontsize=9)


# 1. PRETRAITEMENT DES DONNEES
print("=" * 70)
print("1. PRETRAITEMENT DES DONNEES")
print("=" * 70)

df = pd.read_csv('iris_extended.csv', sep=',')
print(f"Dataset : {df.shape[0]} instances, {df.shape[1]} colonnes")
print(f"Classes : {df['species'].unique().tolist()}")

label_col = 'species'
cat_cols  = ['soil_type']   # colonne categorielle (hors label)

# One-hot sur la colonne categorielle
df_encoded   = pd.get_dummies(df, columns=cat_cols, dtype='int')
feature_cols = [c for c in df_encoded.columns if c != label_col]

X_raw = df_encoded[feature_cols].to_numpy(dtype=float)
y_raw = df_encoded[label_col]

# One-hot sur les labels
y_dummies   = pd.get_dummies(y_raw, dtype='int')
class_names = y_dummies.columns.tolist()   # ['setosa', 'versicolor', 'virginica']
y = y_dummies.to_numpy(dtype=float)

# Split 60 / 20 / 20  (train / val / test)
X_temp, X_test, y_temp, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y_raw)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42,
    stratify=np.argmax(y_temp, axis=1))

print(f"Train : {X_train.shape[0]}  |  Val : {X_val.shape[0]}  |  Test : {X_test.shape[0]}")

# Standardisation — fit sur le train uniquement
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

y_true_test = np.argmax(y_test, axis=1)   # indices des vraies classes (test)

print("Standardisation appliquee (fit sur train uniquement).\n")



#  2. ENTRAÎNER LE GRAND RESEAU 
print("=" * 70)
print("2. ENTRAÎNER LE GRAND RESEAU  hidden=(16,8)  activation=tanh")
print("=" * 70)

grand_nn = GrandNeuralNet(
    hidden_layer_sizes=(16, 8),
    activation='tanh',
    batch_size=16,
    learning_rate=0.05,
    epoch=300
)

grand_nn.fit(X_train_s, y_train, X_val_s, y_val)
plt.savefig('fig_grand_reseau_training.png', dpi=100, bbox_inches='tight')
plt.close()

# Probabilites sur chaque split (utiles pour les items suivants)
proba_grand_train = get_proba(grand_nn, X_train_s)
proba_grand_val   = get_proba(grand_nn, X_val_s)
proba_grand_test  = get_proba(grand_nn, X_test_s)

pred_grand_test = np.argmax(proba_grand_test, axis=1)
acc_grand       = accuracy_score(y_true_test, pred_grand_test)
print(f"\nExactitude du grand reseau sur le jeu de test : {acc_grand:.4f}")

# Logits bruts du train (pour produire les soft labels)
logits_train = grand_nn.predict(X_train_s)   # (3, n_train)


# ── ITEM 1 — Prediction aleatoire + confiance ─────────────────────────────────
print("\n--- ITEM 1 : Prediction aleatoire sur le jeu de test ---")

idx1       = np.random.randint(0, X_test_s.shape[0])
prob1      = proba_grand_test[idx1]
pred1      = np.argmax(prob1)
confiance1 = prob1[pred1]

print(f"  Instance n°{idx1}")
print(f"  Vraie classe         : {class_names[y_true_test[idx1]]}")
print(f"  Classe predite       : {class_names[pred1]}")
print(f"  Confiance            : {confiance1:.4f}")
print(f"  Distribution (prob.) : { {class_names[i]: f'{prob1[i]:.4f}' for i in range(3)} }")


# ── ITEM 2 — Matrice de confusion ─────────────────────────────────────────────
print("\n--- ITEM 2 : Matrice de confusion ---")

cm = confusion_matrix(y_true_test, pred_grand_test)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, colorbar=False)
ax.set_title("Matrice de confusion — Grand reseau")
plt.tight_layout()
plt.savefig('fig_confusion_grand_reseau.png', dpi=100, bbox_inches='tight')
plt.close()

per_class_err = []
for i, name in enumerate(class_names):
    total   = cm[i].sum()
    correct = cm[i, i]
    err     = (total - correct) / total if total > 0 else 0
    per_class_err.append((name, err))
    print(f"  Erreur {name:12s} : {err:.4f}")

hardest = max(per_class_err, key=lambda x: x[1])
print(f"  -> Classe la plus difficile : '{hardest[0]}' (erreur = {hardest[1]:.4f})")


# ── ITEM 3 — Sur-apprentissage ? ──────────────────────────────────────────────
print("\n--- ITEM 3 : Sur-apprentissage ? ---")

acc_train_grand = accuracy_score(np.argmax(y_train, axis=1),
                                 np.argmax(proba_grand_train, axis=1))
acc_val_grand   = accuracy_score(np.argmax(y_val, axis=1),
                                 np.argmax(proba_grand_val, axis=1))

print(f"  Exactitude train      : {acc_train_grand:.4f}")
print(f"  Exactitude validation : {acc_val_grand:.4f}")
gap = acc_train_grand - acc_val_grand
if gap > 0.05:
    print(f"  -> GAP = {gap:.4f}  =>  PROBABLE SUR-APPRENTISSAGE")
else:
    print(f"  -> GAP = {gap:.4f}  =>  Pas de sur-apprentissage significatif")


#  3. DISTRIBUTIONS ADOUCIES  (τ-softmax) 
print("\n" + "=" * 70)
print("3. DISTRIBUTIONS ADOUCIES  (τ-softmax)")
print("=" * 70)

TAU_VALEURS = [0.5, 1, 2, 5]
TAU_CHOISI  = 2.0

print("\n--- ITEM 4 : Distributions adoucies pour differentes valeurs de τ ---")

idx4 = 0   # instance de demonstration (jeu de test)
fig, axes = plt.subplots(1, len(TAU_VALEURS), figsize=(14, 4))
fig.suptitle(f"Distributions adoucies — instance n°{idx4} (jeu de test)", fontsize=13)

for ax, tau in zip(axes, TAU_VALEURS):
    logits4 = grand_nn.predict(X_test_s[idx4:idx4+1])   # (3, 1)
    probs4  = softmax(logits4, tau).flatten()
    bar_proba(ax, probs4, class_names, title=f"τ = {tau}")
    if tau == TAU_VALEURS[0]:
        ax.set_ylabel("Probabilite")

plt.tight_layout()
plt.savefig('fig_distributions_adoucies.png', dpi=100, bbox_inches='tight')
plt.close()

print("  Figure sauvegardee : fig_distributions_adoucies.png")
print(f"  τ choisi pour la suite : τ = {TAU_CHOISI}")
print("  Justification : τ=2 adoucit suffisamment les distributions pour que")
print("  les classes minoritaires reçoivent un signal non nul, sans uniformiser")
print("  au point de perdre l'information discriminante.")



#4. CONDITION A — Entraînement sur les vraies etiquettes
print("\n" + "=" * 70)
print("4. CONDITION A — Reseau simplifie hidden=(4,) sur les vraies etiquettes")
print("=" * 70)

y_train_A = y_train   # one-hot (n_train, 3)

nn_A = GrandNeuralNet(hidden_layer_sizes=(4,), activation='tanh',
                      batch_size=16, learning_rate=0.05, epoch=300)
nn_A.fit(X_train_s, y_train_A, X_val_s, y_val)
plt.savefig('fig_training_condition_A.png', dpi=100, bbox_inches='tight')
plt.close()



#  5. CONDITION B — Entraînement sur les soft labels (τ = 1)   
print("\n" + "=" * 70)
print("5. CONDITION B — Reseau simplifie hidden=(4,) sur soft labels τ=1")
print("=" * 70)

y_train_B = softmax(logits_train, tau=1.0).T   # (n_train, 3)

nn_B = GrandNeuralNet(hidden_layer_sizes=(4,), activation='tanh',
                      batch_size=16, learning_rate=0.05, epoch=300)
nn_B.fit(X_train_s, y_train_B, X_val_s, y_val)
plt.savefig('fig_training_condition_B.png', dpi=100, bbox_inches='tight')
plt.close()


# 6. CONDITION C — Entraînement sur les soft labels adoucis (τ = 2) 
print("\n" + "=" * 70)
print(f"6. CONDITION C — Reseau simplifie hidden=(4,) sur soft labels τ={TAU_CHOISI}")
print("=" * 70)

y_train_C = softmax(logits_train, tau=TAU_CHOISI).T   # (n_train, 3)

nn_C = GrandNeuralNet(hidden_layer_sizes=(4,), activation='tanh',
                      batch_size=16, learning_rate=0.05, epoch=300)
nn_C.fit(X_train_s, y_train_C, X_val_s, y_val)
plt.savefig('fig_training_condition_C.png', dpi=100, bbox_inches='tight')
plt.close()


# 7. COMPARAISON DES TROIS CONDITIONS
print("\n" + "=" * 70)
print("7. COMPARAISON DES TROIS CONDITIONS")
print("=" * 70)

# Probabilites sur le jeu de test pour chaque modele
proba_A_test = get_proba(nn_A, X_test_s)
proba_B_test = get_proba(nn_B, X_test_s)
proba_C_test = get_proba(nn_C, X_test_s)

pred_A = np.argmax(proba_A_test, axis=1)
pred_B = np.argmax(proba_B_test, axis=1)
pred_C = np.argmax(proba_C_test, axis=1)

acc_A = accuracy_score(y_true_test, pred_A)
acc_B = accuracy_score(y_true_test, pred_B)
acc_C = accuracy_score(y_true_test, pred_C)

print(f"\n  Exactitudes sur le jeu de test :")
print(f"    Grand reseau : {acc_grand:.4f}")
print(f"    Condition A  : {acc_A:.4f}  (vraies etiquettes)")
print(f"    Condition B  : {acc_B:.4f}  (soft labels τ=1)")
print(f"    Condition C  : {acc_C:.4f}  (soft labels τ={TAU_CHOISI})")


# ── ITEM 5 — Probabilites sur une instance donnee ─────────────────────────────
print("\n--- ITEM 5 : Probabilites de sortie comparees sur une instance ---")

diff_mask    = (pred_A != pred_B) | (pred_B != pred_C) | (pred_A != pred_C)
diff_indices = np.where(diff_mask)[0]
idx5 = int(diff_indices[0]) if len(diff_indices) > 0 else 0
note = "(predictions divergentes)" if len(diff_indices) > 0 else "(aucune divergence, instance 0)"

print(f"  Instance n°{idx5}  {note}")
print(f"  Vraie classe : {class_names[y_true_test[idx5]]}")
print(f"\n  {'Modele':<20} {'setosa':>10} {'versicolor':>12} {'virginica':>11}  Predit")
for name, proba in [("Grand reseau",   proba_grand_test),
                    ("Condition A",    proba_A_test),
                    ("Condition B",    proba_B_test),
                    ("Condition C",    proba_C_test)]:
    p    = proba[idx5]
    pred = class_names[np.argmax(p)]
    print(f"  {name:<20} {p[0]:>10.4f} {p[1]:>12.4f} {p[2]:>11.4f}  {pred}")

fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
fig.suptitle(f"Probabilites de sortie — Instance n°{idx5}", fontsize=13)
for ax, (name, proba) in zip(axes, [
        ("Grand reseau",           proba_grand_test),
        ("Cond. A (labels)",       proba_A_test),
        ("Cond. B (τ=1)",          proba_B_test),
        (f"Cond. C (τ={TAU_CHOISI})", proba_C_test)]):
    bar_proba(ax, proba[idx5], class_names, title=name)

plt.tight_layout()
plt.savefig('fig_item5_comparaison_proba.png', dpi=100, bbox_inches='tight')
plt.close()
print("  Figure sauvegardee : fig_item5_comparaison_proba.png")


# ── ITEM 6 — Instance avec divergence A vs C ──────────────────────────────────
print("\n--- ITEM 6 : Instance avec divergence A vs C ---")

mask_AC    = pred_A != pred_C
indices_AC = np.where(mask_AC)[0]

if len(indices_AC) > 0:
    idx6      = int(indices_AC[0])
    correct_A = pred_A[idx6] == y_true_test[idx6]
    correct_C = pred_C[idx6] == y_true_test[idx6]
    print(f"  Instance n°{idx6}")
    print(f"  Vraie classe : {class_names[y_true_test[idx6]]}")
    print(f"  Condition A  : {class_names[pred_A[idx6]]}  ({'OK' if correct_A else 'ERREUR'})")
    print(f"  Condition C  : {class_names[pred_C[idx6]]}  ({'OK' if correct_C else 'ERREUR'})")
    if correct_C and not correct_A:
        print("  -> C a raison : les soft labels ont apporte une meilleure supervision")
    elif correct_A and not correct_C:
        print("  -> A a raison : les vrais labels restent plus fiables dans ce cas")
    else:
        print("  -> Cas ambigu : les deux ont le meme resultat (corrects ou errones)")
else:
    print("  Aucune divergence A vs C dans le jeu de test.")


# ── ITEM 7 — Ressemblance au grand reseau sur plusieurs instances ──────────────
print("\n--- ITEM 7 : Proximite de chaque condition au grand reseau (KL) ---")

kl_A = kl_divergence(proba_A_test, proba_grand_test)
kl_B = kl_divergence(proba_B_test, proba_grand_test)
kl_C = kl_divergence(proba_C_test, proba_grand_test)

print(f"  KL(A || Grand)  = {kl_A:.6f}")
print(f"  KL(B || Grand)  = {kl_B:.6f}")
print(f"  KL(C || Grand)  = {kl_C:.6f}")
closest = min([("A", kl_A), ("B", kl_B), ("C", kl_C)], key=lambda x: x[1])
print(f"  -> Condition {closest[0]} est la plus proche du grand reseau (KL le plus bas)")

n_viz = 6
fig, axes = plt.subplots(n_viz, 4, figsize=(16, 3 * n_viz))
fig.suptitle("ITEM 7 — Grand reseau vs A vs B vs C sur plusieurs instances", fontsize=13)
for col, title in enumerate(["Grand reseau", "Cond. A (labels)",
                               "Cond. B (τ=1)", f"Cond. C (τ={TAU_CHOISI})"]):
    axes[0, col].set_title(title, fontsize=11)
for row in range(n_viz):
    for col, proba in enumerate([proba_grand_test, proba_A_test,
                                  proba_B_test, proba_C_test]):
        ax = axes[row, col]
        bar_proba(ax, proba[row], class_names)
        if col == 0:
            ax.set_ylabel(f"inst. {row}", fontsize=9)

plt.tight_layout()
plt.savefig('fig_item7_multi_instances.png', dpi=100, bbox_inches='tight')
plt.close()
print("  Figure sauvegardee : fig_item7_multi_instances.png")


# ── ITEM 8 — Quand C est-elle peu utile ? ─────────────────────────────────────
print("\n--- ITEM 8 : Quand la condition C est-elle peu utile / contre-productive ? ---")
print("""
  1. Quand le grand reseau est lui-meme peu fiable :
     Si le grand reseau a mal appris ou a fortement sur-appris, ses distributions
     propagent ses erreurs au reseau simplifie.

  2. Quand les classes sont tres bien separees :
     Le grand reseau produit des distributions tres piquees (prob. ≈ 1).
     Les soft labels n'apportent rien de plus que les vrais labels one-hot.

  3. Quand τ est mal calibre :
     Un τ >> 5 uniformise les distributions (perte d'information discriminante).
     Un τ < 1 les concentre encore davantage (aucun benefice par rapport a A).

  4. Quand le jeu d'entrainement est tres petit :
     Le grand reseau memorise sans generaliser ; distiller ces artefacts
     est contre-productif pour le reseau simplifie.
""")


print("=" * 70)
print("8. CONCLUSION")
print("=" * 70)
print(f"""
  Condition A — Exactitude test : {acc_A:.4f}
    Entrainement classique sur les vrais labels one-hot.
    Le reseau sait uniquement a quelle classe appartient chaque instance ;
    il ne recoit aucune information sur les ressemblances inter-classes.

  Condition B — Exactitude test : {acc_B:.4f}
    Entrainement sur les sorties softmax (τ=1) du grand reseau.
    Si le grand reseau est tres confiant, ces distributions sont aussi piquees
    que des one-hot => peu de difference pratique avec la condition A.

  Condition C — Exactitude test : {acc_C:.4f}
    Entrainement sur les distributions adoucies (τ={TAU_CHOISI}).
    Les classes minoritaires reçoivent une probabilite non nulle qui encode
    les similarites apprises par le grand reseau. Cela guide mieux le gradient
    sur les instances ambigues proches des frontieres de decision.

  Pourquoi les probabilites minoritaires sont-elles utiles ?
    Elles encodent la structure de l'espace des donnees : si le grand reseau
    attribue P(versicolor) = 0.12 a une instance setosa, c'est parce que cette
    instance ressemble partiellement a versicolor. Cette information de
    "degre de ressemblance" est perdue avec les labels 0/1.

  Proximite au grand reseau (KL divergence) :
    KL(A || Grand) = {kl_A:.6f}
    KL(B || Grand) = {kl_B:.6f}
    KL(C || Grand) = {kl_C:.6f}
    -> Condition {closest[0]} reproduit le mieux le comportement du grand reseau.
    La difference est la plus marquee sur les instances proches des frontieres,
    la ou le grand reseau exprime une incertitude non nulle.
""")

