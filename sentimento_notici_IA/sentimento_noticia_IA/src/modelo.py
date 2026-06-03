"""
=============================================================
  ANALISADOR DE SENTIMENTOS EM NOTÍCIAS
  Projeto Académico - NLP com Machine Learning
  | Bibliotecas: scikit-learn, nltk
=============================================================
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
from sklearn.pipeline import Pipeline
import re
import warnings
warnings.filterwarnings('ignore')


# ─── PRÉ-PROCESSAMENTO ──────────────────────────────────────

def limpar_texto(texto: str) -> str:
    """
    Limpa e normaliza o texto de entrada.
    Remove pontuação, números e caracteres especiais.
    Converte para minúsculas.
    """
    texto = texto.lower()
    texto = re.sub(r'[^\w\sáàâãéèêíïóôõúüçñ]', ' ', texto)
    texto = re.sub(r'\d+', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto


# Stopwords em português (sem dependência de download NLTK)
STOPWORDS_PT = {
    'a', 'ao', 'aos', 'aquela', 'aquelas', 'aquele', 'aqueles',
    'aquilo', 'as', 'até', 'com', 'como', 'da', 'das', 'de',
    'dela', 'delas', 'dele', 'deles', 'depois', 'do', 'dos',
    'e', 'ela', 'elas', 'ele', 'eles', 'em', 'entre', 'era',
    'essa', 'essas', 'esse', 'esses', 'esta', 'estas', 'este',
    'estes', 'eu', 'foi', 'foram', 'há', 'isso', 'isto',
    'já', 'lhe', 'lhes', 'mais', 'mas', 'me', 'mesmo', 'meu',
    'minha', 'muito', 'na', 'nas', 'nem', 'no', 'nos', 'nós',
    'o', 'os', 'ou', 'para', 'pela', 'pelas', 'pelo', 'pelos',
    'por', 'que', 'quem', 'se', 'sem', 'ser', 'seu', 'seus',
    'só', 'sua', 'suas', 'também', 'te', 'tem', 'ter', 'teu',
    'tua', 'tuas', 'tudo', 'um', 'uma', 'umas', 'uns', 'você',
    'vocês', 'vos', 'à', 'às', 'é', 'não', 'foi', 'que',
    'pela', 'pelo', 'este', 'esta', 'estes', 'estas'
}


def remover_stopwords(texto: str) -> str:
    palavras = texto.split()
    return ' '.join([p for p in palavras if p not in STOPWORDS_PT])


def preprocessar(texto: str) -> str:
    texto = limpar_texto(texto)
    texto = remover_stopwords(texto)
    return texto


# ─── CARREGAMENTO DE DADOS ───────────────────────────────────

def carregar_dados(caminho: str) -> pd.DataFrame:
    df = pd.read_csv(caminho)
    df.columns = df.columns.str.strip()
    df['texto'] = df['texto'].str.strip('"').str.strip()
    df['texto_processado'] = df['texto'].apply(preprocessar)
    print(f"✓ Dataset carregado: {len(df)} amostras")
    print(f"  Distribuição: {df['sentimento'].value_counts().to_dict()}")
    return df


# ─── MODELOS ────────────────────────────────────────────────

def criar_pipelines() -> dict:
    """
    Cria 3 pipelines de ML para comparação:
    - Regressão Logística (baseline robusto)
    - Naive Bayes Multinomial (clássico NLP)
    - SVM Linear (frequentemente o melhor em texto)
    """
    tfidf_params = {
        'tfidf__ngram_range': (1, 2),
        'tfidf__max_features': 5000,
        'tfidf__min_df': 1,
        'tfidf__sublinear_tf': True,
    }

    pipelines = {
        'Regressão Logística': Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                                      sublinear_tf=True, min_df=1)),
            ('clf', LogisticRegression(max_iter=1000, C=1.0, random_state=42))
        ]),
        'Naive Bayes': Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                                      min_df=1)),
            ('clf', MultinomialNB(alpha=0.5))
        ]),
        'SVM Linear': Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                                      sublinear_tf=True, min_df=1)),
            ('clf', LinearSVC(max_iter=2000, C=1.0, random_state=42))
        ]),
    }
    return pipelines


# ─── TREINO E AVALIAÇÃO ──────────────────────────────────────

def treinar_e_avaliar(df: pd.DataFrame) -> dict:
    X = df['texto_processado']
    y = df['sentimento']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print(f"\n📊 Divisão dos dados:")
    print(f"   Treino: {len(X_train)} amostras | Teste: {len(X_test)} amostras\n")

    pipelines = criar_pipelines()
    resultados = {}
    melhor_score = 0
    melhor_nome = None
    melhor_pipeline = None

    for nome, pipeline in pipelines.items():
        print(f"🔄 A treinar: {nome}...")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred,
                               labels=['positivo', 'negativo', 'neutro'])

        resultados[nome] = {
            'accuracy': round(acc, 4),
            'f1_weighted': round(f1, 4),
            'report': report,
            'confusion_matrix': cm.tolist(),
            'pipeline': pipeline
        }

        print(f"   Accuracy: {acc:.2%}  |  F1: {f1:.2%}")

        if acc > melhor_score:
            melhor_score = acc
            melhor_nome = nome
            melhor_pipeline = pipeline

    print(f"\n🏆 Melhor modelo: {melhor_nome} ({melhor_score:.2%})")
    return resultados, melhor_nome, melhor_pipeline, X_test, y_test


# ─── GUARDAR MODELO ─────────────────────────────────────────

def guardar_modelo(pipeline, caminho: str):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    with open(caminho, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"✓ Modelo guardado em: {caminho}")


def carregar_modelo(caminho: str):
    with open(caminho, 'rb') as f:
        return pickle.load(f)


# ─── PREDIÇÃO ────────────────────────────────────────────────

def prever_sentimento(texto: str, pipeline) -> dict:
    """
    Prevê o sentimento de um texto e retorna probabilidades.
    """
    texto_proc = preprocessar(texto)

    predicao = pipeline.predict([texto_proc])[0]

    # Probabilidades (não disponível em LinearSVC diretamente)
    try:
        probs = pipeline.predict_proba([texto_proc])[0]
        classes = pipeline.classes_
        probabilidades = {cls: round(float(p), 4)
                          for cls, p in zip(classes, probs)}
    except AttributeError:
        probabilidades = {predicao: 1.0}

    return {
        'texto_original': texto,
        'texto_processado': texto_proc,
        'sentimento': predicao,
        'probabilidades': probabilidades
    }


# ─── RELATÓRIO ──────────────────────────────────────────────

def gerar_relatorio(resultados: dict, caminho: str):
    linhas = []
    linhas.append("=" * 60)
    linhas.append("  RELATÓRIO - ANÁLISE DE SENTIMENTOS EM NOTÍCIAS")
    linhas.append("=" * 60)

    for nome, res in resultados.items():
        linhas.append(f"\n📌 {nome}")
        linhas.append(f"   Accuracy  : {res['accuracy']:.2%}")
        linhas.append(f"   F1-Score  : {res['f1_weighted']:.2%}")
        linhas.append(f"   Matriz de Confusão (pos/neg/neu):")
        for row in res['confusion_matrix']:
            linhas.append(f"     {row}")

    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    with open(caminho, 'w', encoding='utf-8') as f:
        f.write('\n'.join(linhas))

    print(f"\n✓ Relatório guardado em: {caminho}")
    return '\n'.join(linhas)


# ─── MAIN ────────────────────────────────────────────────────

if __name__ == '__main__':
    BASE = os.path.dirname(os.path.dirname(__file__))

    # 1. Carregar dados
    df = carregar_dados(os.path.join(BASE, 'data', 'noticias.csv'))

    # 2. Treinar modelos
    resultados, melhor_nome, melhor_pipeline, X_test, y_test = \
        treinar_e_avaliar(df)

    # 3. Guardar melhor modelo
    guardar_modelo(melhor_pipeline,
                   os.path.join(BASE, 'models', 'modelo_sentimento.pkl'))

    # 4. Gerar relatório
    gerar_relatorio(resultados,
                    os.path.join(BASE, 'reports', 'resultados.txt'))

    # 5. Exemplos de predição
    print("\n🔍 Exemplos de Predição:")
    exemplos = [
        "O governo anunciou medidas positivas para a economia nacional.",
        "A crise financeira agrava-se e preocupa os especialistas.",
        "O parlamento debateu o novo orçamento de estado hoje."
    ]
    for ex in exemplos:
        res = prever_sentimento(ex, melhor_pipeline)
        emoji = {'positivo': '😊', 'negativo': '😟', 'neutro': '😐'}
        print(f"\n  Texto: {ex[:60]}...")
        print(f"  Sentimento: {emoji.get(res['sentimento'], '')} {res['sentimento'].upper()}")
        if len(res['probabilidades']) > 1:
            print(f"  Probabilidades: {res['probabilidades']}")
