import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

class CreditRiskPipeline:
    def __init__(self, model_type='tree'):
        self.model_type = model_type
        self.pipeline = None

    def _clean_data(self, df):
        df = df.copy()
        renda = df['renda_mensal'].replace('?', np.nan).apply(lambda x: str(x).strip().replace('"', '') if pd.notna(x) else x)
        df['renda_mensal'] = pd.to_numeric(renda, errors='coerce')
        
        df['dti_ratio'] = df['valor_emprestimo'] / df['renda_mensal'].replace(0, 1)
        return df

    def build_pipeline(self):
        num_features = ['idade', 'renda_mensal', 'valor_emprestimo', 'score_credito', 'tempo_emprego_anos', 'dti_ratio']
        cat_features = ['estado_civil', 'canal_aquisicao']

        num_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        cat_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        preprocessor = ColumnTransformer([
            ('num', num_transformer, num_features),
            ('cat', cat_transformer, cat_features)
        ])

        if self.model_type == 'tree':
            clf = DecisionTreeClassifier(max_depth=4, class_weight='balanced', random_state=42)
        else:
            clf = LogisticRegression(class_weight='balanced', random_state=42)
        
        self.pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])

    def run(self, data_path):
        df = pd.read_csv(data_path)
        df = self._clean_data(df)
        
        X = df.drop(columns=['inadimplente', 'cliente_id', 'nome', 'data_cadastro', 'ultima_compra'])
        y = df['inadimplente']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        self.build_pipeline()
        self.pipeline.fit(X_train, y_train)
        y_pred = self.pipeline.predict(X_test)
        
        return y_test, y_pred, confusion_matrix(y_test, y_pred)