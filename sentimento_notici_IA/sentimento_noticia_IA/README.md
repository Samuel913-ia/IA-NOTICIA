# 🧠 Análise de Sentimentos em Notícias
### Projeto Académico — NLP com Machine Learning

> **Sem APIs externas** | Python 3.8+ | PyCharm | Scikit-learn

---

## 📂 Estrutura do Projeto

```
sentiment_news/
├── data/
│   └── noticias.csv          ← Dataset com notícias etiquetadas
├── models/
│   └── modelo_sentimento.pkl ← Modelo treinado (gerado automaticamente)
├── reports/
│   └── resultados.txt        ← Relatório de avaliação dos modelos
├── src/
│   ├── modelo.py             ← Pipeline de ML (treino, avaliação, predição)
│   └── app_demo.py           ← Interface web local (sem Flask/Django)
└── README.md
```

---

## ⚙️ Instalação

```bash
pip install scikit-learn pandas numpy
```

---

## 🚀 Como Executar

### 1. Apenas o modelo (linha de comandos)
```bash
python src/modelo.py
```
Treina os 3 modelos, guarda o melhor e mostra exemplos de predição.

### 2. Interface Web Interativa
```bash
python src/app_demo.py
```
Abre o browser em `http://localhost:8080`

---

## 🤖 Algoritmos Comparados

| Modelo | Técnica | Vantagem |
|---|---|---|
| **Regressão Logística** | Classificação linear | Robusto, interpretável |
| **Naive Bayes** | Probabilístico | Rápido, bom com texto |
| **SVM Linear** | Margem máxima | Excelente em alta dimensão |

Todos usam **TF-IDF com bigramas** para vectorização do texto.

---

## 🔬 Conceitos Académicos Abordados

- **Pré-processamento NLP**: limpeza, normalização, remoção de stopwords
- **Vectorização TF-IDF**: representação numérica de texto
- **N-gramas**: captura de contexto local (bigramas)
- **Classificação supervisionada**: treino com dados etiquetados
- **Avaliação de modelos**: Accuracy, F1-Score, Matriz de Confusão
- **Pipeline scikit-learn**: encadeamento de transformações

---

## 📊 Fluxo do Sistema

```
Texto entrada
    ↓
Pré-processamento (limpeza + stopwords)
    ↓
Vectorização TF-IDF
    ↓
Classificador (Regressão Logística)
    ↓
Sentimento + Probabilidades
```

---

## ➕ Como Adicionar Mais Dados

Edita o ficheiro `data/noticias.csv` e adiciona linhas no formato:

```csv
"Texto da notícia aqui",positivo
"Outra notícia",negativo
"Mais uma",neutro
```

Depois corre `python src/modelo.py` para retreinar.

---

*Projeto desenvolvido com Python puro — sem APIs externas, sem chaves, funciona 100% offline.*
