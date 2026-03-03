from src.pipeline import CreditRiskPipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def main():
    for m_type in ['tree', 'logistic']:
        print(f"\n" + "="*40)
        print(f"EXPERIMENTO: {m_type.upper()}")
        print("="*40)
        
        pipe = CreditRiskPipeline(model_type=m_type)
        y_test, y_pred, cm = pipe.run('risco_credito.csv')
        
        print(classification_report(y_test, y_pred, zero_division=0))
        
        fig, ax = plt.subplots(figsize=(6, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Saudável', 'Inadimplente'])
        disp.plot(cmap='Blues', ax=ax)
        plt.title(f'Matriz de Confusão - {m_type}')
        plt.show()

if __name__ == "__main__":
    main()