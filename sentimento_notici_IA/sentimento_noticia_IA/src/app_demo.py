"""
Interface de demonstração do Analisador de Sentimentos.
Executa um servidor HTTP local sem dependências externas.
Uso: python src/app_demo.py
"""

import os
import sys
import json
import pickle
import re
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

# Adicionar path do projeto
BASE = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(BASE, 'src'))

from modelo import preprocessar, prever_sentimento, carregar_modelo, \
    carregar_dados, treinar_e_avaliar, guardar_modelo

MODEL_PATH = os.path.join(BASE, 'models', 'modelo_sentimento.pkl')
DATA_PATH  = os.path.join(BASE, 'data', 'noticias.csv')

# Treinar se modelo não existir
if not os.path.exists(MODEL_PATH):
    df = carregar_dados(DATA_PATH)
    _, _, pipeline, _, _ = treinar_e_avaliar(df)
    guardar_modelo(pipeline, MODEL_PATH)

PIPELINE = carregar_modelo(MODEL_PATH)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # silenciar logs

    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(HTML.encode('utf-8'))

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        body   = self.rfile.read(length).decode('utf-8')
        params = parse_qs(body)
        texto  = params.get('texto', [''])[0].strip()

        if texto:
            resultado = prever_sentimento(texto, PIPELINE)
        else:
            resultado = {'erro': 'Texto vazio'}

        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.end_headers()
        self.wfile.write(json.dumps(resultado, ensure_ascii=False).encode('utf-8'))


HTML = """<!DOCTYPE html>
<html lang="pt">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Analisador de Sentimentos · NLP</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Serif+Display:ital@0;1&display=swap');

  :root {
    --bg: #0d0f14;
    --surface: #14171f;
    --border: #252935;
    --accent-pos: #3dffa0;
    --accent-neg: #ff4d6d;
    --accent-neu: #6eb5ff;
    --text: #e8eaf0;
    --muted: #5a6175;
    --mono: 'Space Mono', monospace;
    --serif: 'DM Serif Display', serif;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--mono);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 48px 16px;
  }

  header {
    text-align: center;
    margin-bottom: 48px;
  }

  .tag {
    display: inline-block;
    font-size: 10px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 4px 12px;
    border-radius: 100px;
    margin-bottom: 16px;
  }

  h1 {
    font-family: var(--serif);
    font-size: clamp(2rem, 5vw, 3.2rem);
    line-height: 1.1;
    background: linear-gradient(135deg, #e8eaf0 40%, #6eb5ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }

  h1 em {
    font-style: italic;
    background: linear-gradient(135deg, #3dffa0, #6eb5ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }

  .subtitle {
    color: var(--muted);
    font-size: 12px;
    margin-top: 12px;
    letter-spacing: 1px;
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 32px;
    width: 100%;
    max-width: 680px;
  }

  label {
    display: block;
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 10px;
  }

  textarea {
    width: 100%;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    color: var(--text);
    font-family: var(--mono);
    font-size: 14px;
    line-height: 1.7;
    padding: 16px;
    resize: vertical;
    min-height: 130px;
    transition: border-color .2s;
    outline: none;
  }

  textarea:focus { border-color: var(--accent-neu); }

  .btn {
    display: block;
    width: 100%;
    margin-top: 16px;
    padding: 14px;
    background: transparent;
    border: 1px solid var(--accent-neu);
    color: var(--accent-neu);
    font-family: var(--mono);
    font-size: 13px;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-radius: 10px;
    cursor: pointer;
    transition: background .2s, color .2s;
  }

  .btn:hover { background: var(--accent-neu); color: var(--bg); }
  .btn:disabled { opacity: .4; cursor: not-allowed; }

  /* ─── Resultado ─────────────── */
  #resultado {
    margin-top: 24px;
    display: none;
    animation: fadeUp .4s ease;
  }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  .sentimento-badge {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 20px 24px;
    border-radius: 12px;
    border: 1px solid;
    margin-bottom: 20px;
  }

  .sentimento-badge.positivo {
    background: rgba(61,255,160,.06);
    border-color: var(--accent-pos);
  }
  .sentimento-badge.negativo {
    background: rgba(255,77,109,.06);
    border-color: var(--accent-neg);
  }
  .sentimento-badge.neutro {
    background: rgba(110,181,255,.06);
    border-color: var(--accent-neu);
  }

  .emoji { font-size: 2.2rem; }

  .badge-info .label-small {
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
  }

  .badge-info .sent-name {
    font-family: var(--serif);
    font-size: 1.8rem;
    line-height: 1;
    margin-top: 2px;
  }

  .positivo .sent-name { color: var(--accent-pos); }
  .negativo .sent-name { color: var(--accent-neg); }
  .neutro   .sent-name { color: var(--accent-neu); }

  /* Barras de probabilidade */
  .prob-section { margin-top: 4px; }

  .prob-label {
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 12px;
  }

  .prob-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 10px;
  }

  .prob-name {
    width: 72px;
    font-size: 11px;
    color: var(--muted);
    text-transform: capitalize;
  }

  .prob-bar-bg {
    flex: 1;
    height: 6px;
    background: var(--border);
    border-radius: 100px;
    overflow: hidden;
  }

  .prob-bar {
    height: 100%;
    border-radius: 100px;
    transition: width .6s cubic-bezier(.4,0,.2,1);
  }

  .bar-positivo { background: var(--accent-pos); }
  .bar-negativo { background: var(--accent-neg); }
  .bar-neutro   { background: var(--accent-neu); }

  .prob-pct {
    width: 42px;
    text-align: right;
    font-size: 11px;
    color: var(--muted);
  }

  /* Exemplos */
  .exemplos {
    width: 100%;
    max-width: 680px;
    margin-top: 32px;
  }

  .exemplos-title {
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 12px;
  }

  .exemplos-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 10px;
  }

  .exemplo-btn {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    color: var(--text);
    font-family: var(--mono);
    font-size: 11px;
    line-height: 1.5;
    cursor: pointer;
    text-align: left;
    transition: border-color .2s;
  }

  .exemplo-btn:hover { border-color: var(--accent-neu); }

  .exemplo-tag {
    display: block;
    font-size: 9px;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 6px;
  }

  .tag-pos { color: var(--accent-pos); }
  .tag-neg { color: var(--accent-neg); }
  .tag-neu { color: var(--accent-neu); }

  footer {
    margin-top: 48px;
    font-size: 11px;
    color: var(--muted);
    letter-spacing: 1px;
    text-align: center;
  }

  .spinner {
    display: inline-block;
    width: 14px; height: 14px;
    border: 2px solid var(--border);
    border-top-color: var(--accent-neu);
    border-radius: 50%;
    animation: spin .6s linear infinite;
    vertical-align: middle;
    margin-right: 6px;
  }

  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>

<header>
  <div class="tag">Projeto Académico · NLP</div>
  <h1>Análise de<br><em>Sentimentos</em> em Notícias</h1>
  <p class="subtitle">Machine Learning · TF-IDF · Scikit-learn </p>
</header>

<div class="card">
  <label for="txt">Insira uma notícia ou manchete</label>
  <textarea id="txt" placeholder="Ex: O governo anunciou novos investimentos em infraestrutura..."></textarea>
  <button class="btn" id="analisar" onclick="analisar()">▶ Analisar Sentimento</button>

  <div id="resultado">
    <div class="sentimento-badge" id="badge">
      <span class="emoji" id="emoji"></span>
      <div class="badge-info">
        <div class="label-small">Sentimento Detectado</div>
        <div class="sent-name" id="sent-name"></div>
      </div>
    </div>

    <div class="prob-section" id="probs-section"></div>
  </div>
</div>

<div class="exemplos">
  <div class="exemplos-title">Exemplos rápidos</div>
  <div class="exemplos-grid">
    <button class="exemplo-btn" onclick="usar('A economia cresceu 4% e bate recorde histórico de exportações.')">
      <span class="exemplo-tag tag-pos">● Positivo</span>
      Economia bate recorde histórico de exportações.
    </button>
    <button class="exemplo-btn" onclick="usar('Crise agrava-se com empresas a fechar e desemprego a subir.')">
      <span class="exemplo-tag tag-neg">● Negativo</span>
      Crise agrava-se e desemprego sobe.
    </button>
    <button class="exemplo-btn" onclick="usar('O parlamento debateu o novo regulamento de telecomunicações.')">
      <span class="exemplo-tag tag-neu">● Neutro</span>
      Parlamento debate regulamento de telecomunicações.
    </button>
  </div>
</div>

<footer>
  Modelo local · Regressão Logística + TF-IDF (bigramas) · Dataset PT
</footer>

<script>
  const EMOJI = { positivo: '😊', negativo: '😟', neutro: '😐' };

  function usar(texto) {
    document.getElementById('txt').value = texto;
    analisar();
  }

  async function analisar() {
    const txt = document.getElementById('txt').value.trim();
    if (!txt) return;

    const btn = document.getElementById('analisar');
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> A analisar...';

    const res = await fetch('/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: 'texto=' + encodeURIComponent(txt)
    });

    const data = await res.json();

    btn.disabled = false;
    btn.innerHTML = '▶ Analisar Sentimento';

    if (data.erro) return;

    const sent  = data.sentimento;
    const badge = document.getElementById('badge');
    const probs = data.probabilidades || {};

    badge.className = 'sentimento-badge ' + sent;
    document.getElementById('emoji').textContent    = EMOJI[sent] || '❓';
    document.getElementById('sent-name').textContent = sent.charAt(0).toUpperCase() + sent.slice(1);

    // Barras de probabilidade
    const section = document.getElementById('probs-section');
    if (Object.keys(probs).length > 1) {
      const ordem = ['positivo', 'negativo', 'neutro'];
      let html = '<div class="prob-label">Distribuição de Probabilidade</div>';
      for (const cls of ordem) {
        if (probs[cls] === undefined) continue;
        const pct = (probs[cls] * 100).toFixed(1);
        html += `
          <div class="prob-row">
            <span class="prob-name">${cls}</span>
            <div class="prob-bar-bg">
              <div class="prob-bar bar-${cls}" style="width:${pct}%"></div>
            </div>
            <span class="prob-pct">${pct}%</span>
          </div>`;
      }
      section.innerHTML = html;
    } else {
      section.innerHTML = '';
    }

    const resultado = document.getElementById('resultado');
    resultado.style.display = 'block';
    resultado.style.animation = 'none';
    void resultado.offsetWidth;
    resultado.style.animation = 'fadeUp .4s ease';
  }

  document.getElementById('txt').addEventListener('keydown', e => {
    if (e.key === 'Enter' && e.ctrlKey) analisar();
  });
</script>
</body>
</html>"""


if __name__ == '__main__':
    PORT = 8080
    server = HTTPServer(('localhost', PORT), Handler)
    print(f"\n🚀 Interface a correr em: http://localhost:{PORT}")
    print("   Pressiona Ctrl+C para parar.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n⏹ Servidor encerrado.")
