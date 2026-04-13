import json
from ortools.sat.python import cp_model

# 1. Chargement des données JSON
with open('subjects.json', 'r', encoding='utf-8') as f:
    subjects_data = json.load(f)
with open('rooms.json', 'r', encoding='utf-8') as f:
    rooms_data = json.load(f)

# 2. Définition des Ensembles (Sets) [cite: 14, 15]
# Pour l'exemple, nous prenons le Niveau 4, Semestre 2
C = ["Niveau_4"] # Classes
S_c = subjects_data['niveau']["4"]["s2"]['subjects'] # Cours autorisés (Sc)
S = [s['code'] for s in S_c] # Codes des cours
R = [r['num'] for r in rooms_data['Informatique']] # Salles
D = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi"] # Jours (1..6)
P = [1, 2, 3, 4, 5] # Périodes (1..5)

# Poids wp pour la maximisation du matin 
# On respecte w5 > w4 > w3 > w2 > w1 > 0 
W = {1: 100, 2: 80, 3: 60, 4: 40, 5: 20}

# 3. Initialisation du modèle
model = cp_model.CpModel()

# 4. Variable de Décision X[c,s,r,d,p] 
X = {}
for c in C:
    for s in S:
        for r in R:
            for d in D:
                for p in P:
                    X[(c, s, r, d, p)] = model.NewBoolVar(f'x_{c}_{s}_{r}_{d}_{p}')

# 5. Formulation des Contraintes

# C1: Une classe ne peut pas être à deux endroits/cours à la fois 
for c in C:
    for d in D:
        for p in P:
            model.Add(sum(X[(c, s, r, d, p)] for s in S for r in R) <= 1)

# C2: Chaque cours est programmé exactement une fois par semaine 
for c in C:
    for s in S:
        model.Add(sum(X[(c, s, r, d, p)] for r in R for d in D for p in P) == 1)

# C3: Une salle ne peut pas être occupée par deux classes (Contrainte logique métier)
for r in R:
    for d in D:
        for p in P:
            model.Add(sum(X[(c, s, r, d, p)] for c in C for s in S) <= 1)

# 6. Objectif: Maximisation des cours le matin 
objective_terms = []
for (c, s, r, d, p), var in X.items():
    objective_terms.append(var * W[p])
model.Maximize(sum(objective_terms))

# 7. Résolution
solver = cp_model.CpSolver()
status = solver.Solve(model)

# 8. Affichage des résultats
if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
    print(f"Emploi du temps généré pour {C[0]} :\n")
    for d in D:
        print(f"--- {d} ---")
        for p in P:
            for s in S:
                for r in R:
                    if solver.Value(X[(C[0], s, r, d, p)]) == 1:
                        print(f"P{p} (7h-10h): {s} | Salle: {r}")
else:
    print("Aucune solution trouvée respectant les contraintes.")