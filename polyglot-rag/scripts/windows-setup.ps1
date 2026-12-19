param([switch]$Launch)
$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
if (!(Test-Path '.venv\Scripts\python.exe')) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 venv creation failed' }
}
$python = (Resolve-Path '.venv\Scripts\python.exe').Path
function Run-Python {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Python command failed: $args" }
}
Run-Python -m pip install -r requirements.txt -r polyglot-rag/requirements.txt -e polyglot-rag
Run-Python -m pip check
# Use the dashboard configuration for both indexing and querying.
$env:POLYGLOT__EMBEDDING__MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
$env:POLYGLOT__RERANKER__ENABLED = 'false'
$env:POLYGLOT__GENERATION__PROVIDER = 'echo'
$env:POLYGLOT__STORAGE__INDEX_DIR = Join-Path (Get-Location).Path 'polyglot-rag\storage-streamlit'
Run-Python -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device='cpu'); print(m.get_sentence_embedding_dimension())"
# Preserve the old index before rebuilding.
if (Test-Path $env:POLYGLOT__STORAGE__INDEX_DIR) {
    Move-Item $env:POLYGLOT__STORAGE__INDEX_DIR ($env:POLYGLOT__STORAGE__INDEX_DIR + '.backup-' + [guid]::NewGuid().ToString('N'))
}
Run-Python -m polyglot.cli -c polyglot-rag/streamlit_config.yaml ingest polyglot-rag/demo/corpus
$manifest = Get-Content (Join-Path $env:POLYGLOT__STORAGE__INDEX_DIR 'manifest.json') -Raw | ConvertFrom-Json
if ($manifest.embedding_backend -ne 'sentence-transformers' -or $manifest.chunks -le 0) { throw 'Semantic indexing failed' }
Run-Python -m polyglot.cli -c polyglot-rag/streamlit_config.yaml search 'bge-reranker-v2-m3' --k 5
Run-Python -m polyglot.cli -c polyglot-rag/streamlit_config.yaml eval polyglot-rag/demo/eval_set.jsonl --k 5
if ($Launch) { Run-Python -m streamlit run polyglot-rag/app/streamlit_app.py }
