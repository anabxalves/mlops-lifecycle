# Fintech Credit Scoring Pipeline

Este projeto implementa uma solução de Machine Learning para prever o risco de inadimplência (default) de clientes. A estrutura foi desenhada seguindo princípios de Engenharia de Machine Learning, separando a experimentação acadêmica da lógica de produção robusta.

## Estrutura do Repositório

- `risco_credito.csv`: Dataset base da análise.
- `eda.ipynb`: Análise exploratória de dados (EDA) para identificação de padrões e ruídos.
- `src/`: Core do projeto com a classe `CreditRiskPipeline`.
- `main.py`: Script orquestrador que executa o treino e teste dos modelos.

## Etapas do Projeto

### 1. EDA (Exploração)
Foi identificado desafios reais no dataset:
- Dados ausentes em colunas como `idade` e `renda_mensal`.
- Ruídos de preenchimento (caracteres `?` em vez de valores numéricos).
- Desbalanceamento entre bons e maus pagadores.

### 2. Feature Engineering & Pipeline
Uma pipeline foi construída para automatizar:
- **Limpeza**: Conversão de tipos e tratamento de caracteres especiais.
- **Imputação**: Preenchimento de nulos pela mediana (numéricos) e moda (categóricos).
- **Escalonamento**: Normalização via `StandardScaler` para a Regressão Logística.
- **Encoding**: Transformação de variáveis categóricas via `OneHotEncoder`.
- **Feature**: Criação do **DTI (Debt-to-Income)**, rácio fundamental para análise de risco.

### 3. Modelagem e Teste
Posteriormente, dois modelos clássicos foram comparados:
- **Decision Tree**: Ótima para explicar as regras de negócio ("Se score < X e renda < Y...").
- **Regressão Logística**: Excelente para medir probabilidades de risco de forma linear.

## Como Executar

1. **Criar Ambiente Virtual:**
```bash
   python -m venv venv
   source venv/bin/activate  # Mac/Linux
   venv\Scripts\activate     # Windows
```

2. **Instalar Dependências**
```bash
   pip install -r requirements.txt
```

3. **Executar Pipeline**
```bash
   python main.py
```

## Desafios Técnicos e Soluções

### 1. EDA & Data Cleaning
Foi identificado e tratado:

- Sujeira em Strings: Valores como "3500" (com aspas) e "?" na coluna de renda, convertidos programaticamente para float.
- Dados Ausentes: Tratamento de nulos em `idade` e `renda_mensal` usando imputação estatística dentro da pipeline para evitar data leakage.

### 2. Feature Engineering Avançada
- DTI Ratio (Debt-to-Income): Criamos a métrica de comprometimento de renda, que isoladamente é um preditor de risco mais potente que a renda bruta.

### 3. Estratégias contra Desbalanceamento
Um erro comum em Fintechs é o modelo ignorar a classe minoritária (inadimplentes). Resolvemos isso com:

- Amostragem Estratificada: Uso de `stratify=y` no split de treino/teste, garantindo que o modelo sempre seja testado contra casos reais de inadimplência.
- Class Weight Balancing: Configuramos os modelos com `class_weight='balanced'`. Isso penaliza o algoritmo com mais rigor quando ele erra um inadimplente, forçando um Recall mais alto.

## Limitações e Próximos Passos
Devido ao volume reduzido do dataset (N=3 no teste), a Matriz de Confusão apresenta um cenário idealizado (100% de precisão). Em um cenário real, o foco da análise seria minimizar o quadrante de Falsos Negativos, ajustando o limiar de decisão (threshold) do modelo.