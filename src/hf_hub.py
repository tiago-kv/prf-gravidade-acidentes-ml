"""Integração segura com o Hugging Face Hub para hospedar artefatos de modelo (.joblib).

Nunca versionamos arquivos ``.joblib`` ou ``.pkl`` no Git. Este módulo permite
publicar e baixar o modelo treinado usando exclusivamente variáveis de ambiente
(``HF_TOKEN`` e ``HF_REPO_ID``), documentadas em ``.env.example``, sem hardcode
de credenciais.

Uso:
    # Publicar modelo treinado + métricas (requer HF_TOKEN configurado)
    python -m src.hf_hub upload

    # Baixar modelo hospedado para inferência local
    python -m src.hf_hub download
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.config import BEST_MODEL_PATH, METRICS_JSON_PATH, PROJECT_ROOT


DEFAULT_REPO_ID = "tiago-kv/prf-gravidade-acidentes-ml"
MODEL_FILENAME_IN_HUB = "best_model.joblib"
METRICS_FILENAME_IN_HUB = "model_metrics.json"


def load_local_dotenv(dotenv_path: Path | None = None) -> None:
    """Carrega pares CHAVE=VALOR de um arquivo .env local, sem sobrescrever variáveis já definidas."""
    env_file = dotenv_path or (PROJECT_ROOT / ".env")
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_hub_config(require_token: bool = True) -> tuple[str, str | None]:
    """Lê HF_REPO_ID e HF_TOKEN do ambiente (ou .env local), validando presença segura."""
    load_local_dotenv()
    repo_id = os.environ.get("HF_REPO_ID", DEFAULT_REPO_ID).strip()
    token = os.environ.get("HF_TOKEN", "").strip() or None

    if require_token and (not token or token == "hf_coloque_seu_token_aqui"):
        raise EnvironmentError(
            "Variável de ambiente HF_TOKEN não configurada. "
            "Crie um arquivo .env baseado em .env.example ou exporte HF_TOKEN antes de fazer upload."
        )
    return repo_id, token


def upload_model_to_hub(
    model_path: Path = BEST_MODEL_PATH,
    metrics_path: Path = METRICS_JSON_PATH,
    repo_id: str | None = None,
) -> str:
    """Cria (se necessário) o repositório no Hugging Face Hub e sobe o modelo .joblib + métricas."""
    from huggingface_hub import HfApi

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {model_path.name}. Execute 'python -m src.train' primeiro."
        )

    cfg_repo_id, token = get_hub_config(require_token=True)
    target_repo = repo_id or cfg_repo_id

    api = HfApi(token=token)
    api.create_repo(repo_id=target_repo, repo_type="model", exist_ok=True)

    api.upload_file(
        path_or_fileobj=str(model_path),
        path_in_repo=MODEL_FILENAME_IN_HUB,
        repo_id=target_repo,
        repo_type="model",
        commit_message="feat: publica modelo treinado de gravidade PRF (.joblib)",
    )

    if metrics_path.exists():
        api.upload_file(
            path_or_fileobj=str(metrics_path),
            path_in_repo=METRICS_FILENAME_IN_HUB,
            repo_id=target_repo,
            repo_type="model",
            commit_message="docs: atualiza metricas de avaliacao do modelo",
        )

    return f"https://huggingface.co/{target_repo}"


def download_model_from_hub(
    dest_path: Path = BEST_MODEL_PATH,
    repo_id: str | None = None,
) -> Path:
    """Baixa o modelo .joblib do Hugging Face Hub para uso local em models/."""
    from huggingface_hub import hf_hub_download

    cfg_repo_id, token = get_hub_config(require_token=False)
    target_repo = repo_id or cfg_repo_id
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    downloaded = Path(
        hf_hub_download(
            repo_id=target_repo,
            filename=MODEL_FILENAME_IN_HUB,
            repo_type="model",
            token=token,
            local_dir=str(dest_path.parent),
        )
    )
    if downloaded.resolve() != dest_path.resolve():
        downloaded.replace(dest_path)
    return dest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gerencia publicação e download do modelo PRF no Hugging Face Hub."
    )
    parser.add_argument(
        "action",
        choices=["upload", "download"],
        help="Ação a executar no Hugging Face Hub.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help=f"Repositório de destino no Hub (padrão: HF_REPO_ID ou {DEFAULT_REPO_ID}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.action == "upload":
        url = upload_model_to_hub(repo_id=args.repo_id)
        print(f"Modelo publicado com sucesso em: {url}")
    else:
        path = download_model_from_hub(repo_id=args.repo_id)
        print(f"Modelo baixado com sucesso em: {path.relative_to(PROJECT_ROOT).as_posix()}")
