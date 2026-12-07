# edu_competition_registro_1_2_3_4
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

JERARQUIA_EDUCATIVA = {
    'PhD': 8,
    'Candidate of Sciences': 7,
    "Alumnus (Master's)": 6,
    "Student (Master's)": 5,
    'Alumnus (Specialist)': 4,
    "Alumnus (Bachelor's)": 3,
    'Student (Specialist)': 2,
    "Student (Bachelor's)": 1,
    'Undergraduate applicant': 0,
}

COLS_A_BORRAR = [
    'id',
    'bdate',
    'city',
    'last_seen',
    'occupation_name',
    'career_start',
    'career_end',
    'langs',
]


def preparar_features(df_raw):
  df = df_raw.copy()
  df = df.drop(columns=[c for c in COLS_A_BORRAR if c in df.columns])

  df['education_form'] = df['education_form'].fillna('Full-time')
  df['occupation_type'] = df['occupation_type'].fillna('university')
  df['followers_count'] = pd.to_numeric(
      df['followers_count'], errors='coerce'
  ).fillna(0)

  # Transformación logarítmica vectorizada para reducir asimetría en seguidores
  df['followers_count'] = np.log1p(
      np.clip(df['followers_count'], a_min=0, a_max=None)
  )

  df['occupation_type'] = (df['occupation_type'] != 'university').astype(int)
  df['sex'] = pd.to_numeric(df['sex'], errors='coerce').fillna(1) - 1

  for col in ['life_main', 'people_main']:
    if col in df.columns:
      df[col] = (
          df[col]
          .replace('False', 0)
          .pipe(pd.to_numeric, errors='coerce')
          .fillna(0)
          .astype(int)
      )

  df['education_status'] = (
      df['education_status'].map(JERARQUIA_EDUCATIVA).fillna(-1)
  )
  df = pd.get_dummies(df, columns=['education_form'], dtype=int)
  df = df.fillna(0)
  return df


# ==========================================
# PARTE 1: ENTRENAMIENTO Y BÚSQUEDA DE PARÁMETROS
# ==========================================
df_train = pd.read_csv('train.csv')
df_prep = preparar_features(df_train)

X = df_prep.drop('result', axis=1)
y = df_prep['result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

pipe_knn = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier()),
])

param_grid_knn = {
    'scaler': [StandardScaler(), RobustScaler()],
    'knn__n_neighbors': [3, 5, 7, 11, 15, 21],
    'knn__weights': ['uniform', 'distance'],
    'knn__metric': ['euclidean', 'manhattan', 'cosine'],
}

grid_knn = GridSearchCV(
    pipe_knn,
    param_grid_knn,
    scoring='f1_weighted',
    cv=cv,
    n_jobs=-1,
)
grid_knn.fit(X_train, y_train)

print('Mejores parámetros KNN:', grid_knn.best_params_)
print(f'Mejor score CV (f1_weighted): {grid_knn.best_score_*100:.2f}%')

y_pred_knn = grid_knn.predict(X_test)
print('\n--- KNN Optimizado ---')
print(f'Accuracy: {accuracy_score(y_test, y_pred_knn)*100:.2f}%')
print(confusion_matrix(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn, digits=4))

param_grid_rf = {
    'n_estimators': [200, 400],
    'max_depth': [None, 12, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2'],
    'class_weight': ['balanced', 'balanced_subsample'],
}

grid_rf = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid_rf,
    scoring='f1_weighted',
    cv=cv,
    n_jobs=-1,
)
grid_rf.fit(X_train, y_train)

print('\nMejores parámetros RF:', grid_rf.best_params_)
print(f'Mejor score CV (f1_weighted): {grid_rf.best_score_*100:.2f}%')

y_pred_rf = grid_rf.predict(X_test)
print('\n--- Random Forest Optimizado ---')
print(f'Accuracy: {accuracy_score(y_test, y_pred_rf)*100:.2f}%')
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf, digits=4))


# ==========================================
# PARTE 2: REENTRENAMIENTO COMPLETO Y TEST.CSV
# ==========================================
knn_final = Pipeline([
    ('scaler', grid_knn.best_params_['scaler']),
    ('knn', KNeighborsClassifier(
        n_neighbors=grid_knn.best_params_['knn__n_neighbors'],
        weights=grid_knn.best_params_['knn__weights'],
        metric=grid_knn.best_params_['knn__metric'],
    )),
])
knn_final.fit(X, y)

rf_final = RandomForestClassifier(
    random_state=42,
    n_jobs=-1,
    n_estimators=grid_rf.best_params_['n_estimators'],
    max_depth=grid_rf.best_params_['max_depth'],
    min_samples_split=grid_rf.best_params_['min_samples_split'],
    min_samples_leaf=grid_rf.best_params_['min_samples_leaf'],
    max_features=grid_rf.best_params_['max_features'],
    class_weight=grid_rf.best_params_['class_weight'],
)
rf_final.fit(X, y)

df_test = pd.read_csv('test.csv')
ids_test = df_test['id'] if 'id' in df_test.columns else None

X_test_final = preparar_features(df_test)
if 'result' in X_test_final.columns:
  X_test_final = X_test_final.drop('result', axis=1)

X_test_final = X_test_final.reindex(columns=X.columns, fill_value=0)

pred_knn_test = knn_final.predict(X_test_final)
pred_rf_test = rf_final.predict(X_test_final)

# Registro 3: Votación suave combinando probabilidades de KNN y Random Forest
proba_knn_test = knn_final.predict_proba(X_test_final)
proba_rf_test = rf_final.predict_proba(X_test_final)
clases_rf = rf_final.classes_
proba_blend = 0.5 * proba_knn_test + 0.5 * proba_rf_test
pred_blend_soft = clases_rf[np.argmax(proba_blend, axis=1)]

# Registro 4: Votación ponderada por desempeño en validación cruzada
if grid_rf.best_score_ >= grid_knn.best_score_:
  peso_rf, peso_knn = 0.6, 0.4
else:
  peso_rf, peso_knn = 0.4, 0.6

scores_por_clase = {}
for idx, clase in enumerate(clases_rf):
  scores_por_clase[clase] = (
      peso_rf * (pred_rf_test == clase).astype(float)
      + peso_knn * (pred_knn_test == clase).astype(float)
  )
df_pesos = pd.DataFrame(scores_por_clase)
pred_blend_weighted = df_pesos.idxmax(axis=1).to_numpy()

salida = pd.DataFrame({
    'pred_knn': pred_knn_test,
    'pred_rf': pred_rf_test,
    'pred_soft': pred_blend_soft,
    'pred_weighted': pred_blend_weighted,
})
if ids_test is not None:
  salida.insert(0, 'id', ids_test)

salida.to_csv('predicciones_test.csv', index=False)
print('\nPredicciones guardadas en predicciones_test.csv')

archivo = pd.read_csv('predicciones_test.csv')

# Registro 1: Random Forest
registro_1 = archivo[['id', 'pred_rf']].rename(columns={'pred_rf': 'result'}) if 'id' in archivo.columns else archivo[['pred_rf']].rename(columns={'pred_rf': 'result'})
registro_1.info()
registro_1.to_csv('registro_1.csv', index=False)

# Registro 2: KNN
registro_2 = archivo[['id', 'pred_knn']].rename(columns={'pred_knn': 'result'}) if 'id' in archivo.columns else archivo[['pred_knn']].rename(columns={'pred_knn': 'result'})
registro_2.to_csv('registro_2.csv', index=False)

# Registro 3: Ensemble por probabilidades (soft voting)
registro_3 = archivo[['id', 'pred_soft']].rename(columns={'pred_soft': 'result'}) if 'id' in archivo.columns else archivo[['pred_soft']].rename(columns={'pred_soft': 'result'})
registro_3.to_csv('registro_3.csv', index=False)

# Registro 4: Ensemble ponderado por score CV (weighted voting)
registro_4 = archivo[['id', 'pred_weighted']].rename(columns={'pred_weighted': 'result'}) if 'id' in archivo.columns else archivo[['pred_weighted']].rename(columns={'pred_weighted': 'result'})
registro_4.to_csv('registro_4.csv', index=False)
