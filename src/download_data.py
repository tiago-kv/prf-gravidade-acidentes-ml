"""Download portátil e rastreável dos Dados Abertos da PRF (Acidentes por Ocorrência).

Consulta dinamicamente a página oficial de Dados Abertos da Polícia Rodoviária
Federal (gov.br/prf), identifica os links vigentes de ``Acidentes {ano}
(Agrupados por ocorrência)``, baixa os arquivos em streaming com escrita atômica
(extraindo CSV quando compactado em ZIP) para ``data/raw/`` usando apenas
``pathlib`` e registra metadados de proveniência com SHA-256 em
``data/raw/metadata_coleta.json``.

Uso:
    python -m src.download_data
    python -m src.download_data --anos 2023 2024 2025 --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

from src.config import PROJECT_ROOT, RAW_DATA_DIR

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass


PRF_PORTAL_URL = (
    "https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf"
)
METADATA_PATH = RAW_DATA_DIR / "metadata_coleta.json"

DEFAULT_YEARS = (2023, 2024, 2025)
CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MiB por bloco em streaming
REQUEST_TIMEOUT_SECONDS = 90

GDRIVE_ID_REGEX = re.compile(r"/file/d/([a-zA-Z0-9_-]+)")


def discover_prf_occurrence_links(
    session: requests.Session,
) -> dict[int, dict[str, str]]:
    """Extrai da página oficial da PRF os links de 'Acidentes YYYY (Agrupados por ocorrência)'."""
    resp = session.get(PRF_PORTAL_URL, timeout=REQUEST_TIMEOUT_SECONDS)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    discovered: dict[int, dict[str, str]] = {}
    for tr in soup.find_all("tr"):
        row_text = " ".join(tr.get_text(" ", strip=True).split())
        match_year = re.search(
            r"Acidentes\s+(20\d{2})\s*\(\s*Agrupados\s+por\s+ocorr",
            row_text,
            re.IGNORECASE,
        )
        if not match_year:
            continue

        year = int(match_year.group(1))
        # Prioriza o primeiro link com texto 'Baixar' dentro da linha da tabela
        links = tr.find_all("a", href=True)
        chosen_href = ""
        for a in links:
            a_txt = " ".join(a.get_text(" ", strip=True).split()).lower()
            if "baixar" in a_txt and "drive.google.com" in a["href"]:
                chosen_href = a["href"].strip()
                break
        if not chosen_href:
            for a in links:
                if "drive.google.com" in a["href"]:
                    chosen_href = a["href"].strip()
                    break

        if not chosen_href:
            continue

        id_match = GDRIVE_ID_REGEX.search(chosen_href)
        if not id_match:
            continue

        file_id = id_match.group(1)
        if year not in discovered:
            discovered[year] = {
                "file_id": file_id,
                "url_portal": chosen_href,
                "url_download": (
                    f"https://drive.usercontent.google.com/download"
                    f"?id={file_id}&export=download&confirm=t"
                ),
                "referencia": row_text.split("Baixar")[0].strip(),
            }

    return discovered


def compute_sha256(file_path: Path) -> str:
    """Calcula SHA-256 de um arquivo local em blocos."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_and_extract_csv(
    session: requests.Session,
    download_url: str,
    dest_csv_path: Path,
) -> tuple[int, str, bool]:
    """Baixa arquivo em streaming (ZIP ou CSV) com escrita atômica e salva CSV final."""
    dest_csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_download = dest_csv_path.with_suffix(".download.part")
    tmp_csv = dest_csv_path.with_suffix(".csv.part")

    try:
        with session.get(
            download_url,
            stream=True,
            timeout=REQUEST_TIMEOUT_SECONDS,
            allow_redirects=True,
        ) as resp:
            resp.raise_for_status()
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in content_type:
                raise RuntimeError(
                    f"O servidor retornou HTML em vez do arquivo de dados para: {download_url}"
                )

            written = 0
            with tmp_download.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=CHUNK_SIZE_BYTES):
                    if chunk:
                        fh.write(chunk)
                        written += len(chunk)

        if written == 0:
            raise RuntimeError(f"Arquivo baixado está vazio: {download_url}")

        was_zip = zipfile.is_zipfile(tmp_download)
        if was_zip:
            with zipfile.ZipFile(tmp_download, "r") as zf:
                csv_members = [
                    m for m in zf.namelist() if m.lower().endswith(".csv")
                ]
                if not csv_members:
                    raise RuntimeError(
                        f"Nenhum arquivo .csv encontrado dentro do ZIP: {zf.namelist()}"
                    )
                member = csv_members[0]
                with zf.open(member) as src, tmp_csv.open("wb") as dst:
                    while True:
                        buf = src.read(CHUNK_SIZE_BYTES)
                        if not buf:
                            break
                        dst.write(buf)
            tmp_download.unlink()
            tmp_csv.replace(dest_csv_path)
        else:
            tmp_download.replace(dest_csv_path)

    except Exception:
        for p in (tmp_download, tmp_csv):
            if p.exists():
                p.unlink()
        raise

    size_bytes = dest_csv_path.stat().st_size
    sha256_hex = compute_sha256(dest_csv_path)
    return size_bytes, sha256_hex, was_zip


def load_existing_metadata() -> dict[str, Any]:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def download_prf_years(
    years: list[int],
    force: bool = False,
) -> dict[str, Any]:
    """Orquestra descoberta e download dos CSVs oficiais da PRF em data/raw/."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    existing = load_existing_metadata()
    arquivos_meta: dict[str, Any] = existing.get("arquivos", {})

    with requests.Session() as session:
        session.headers.update(
            {"User-Agent": "prf-gravidade-acidentes-ml/1.0 (estudo-portfolio)"}
        )
        print(f"Consultando página oficial de Dados Abertos da PRF: {PRF_PORTAL_URL}")
        discovered = discover_prf_occurrence_links(session)
        print(
            f"Anos de 'Acidentes (Agrupados por ocorrência)' descobertos: "
            f"{sorted(discovered.keys())}"
        )

        for year in years:
            if year not in discovered:
                raise LookupError(
                    f"Ano {year} não encontrado na tabela oficial da PRF. "
                    f"Anos disponíveis: {sorted(discovered.keys())}"
                )

            info = discovered[year]
            dest_path = RAW_DATA_DIR / f"datatran{year}.csv"
            rel_path = dest_path.relative_to(PROJECT_ROOT).as_posix()

            if dest_path.exists() and not force:
                size_bytes = dest_path.stat().st_size
                print(
                    f"[{year}] Arquivo já existe ({rel_path}, {size_bytes / 1e6:.2f} MB). "
                    "Use --force para baixar novamente."
                )
                if str(year) not in arquivos_meta:
                    arquivos_meta[str(year)] = {
                        "arquivo_local": rel_path,
                        "referencia_portal": info["referencia"],
                        "gdrive_file_id": info["file_id"],
                        "url_download": info["url_download"],
                        "tamanho_bytes": size_bytes,
                        "sha256": compute_sha256(dest_path),
                        "baixado_em_utc": datetime.now(timezone.utc).isoformat(),
                    }
                continue

            print(f"[{year}] Baixando {info['referencia']} (ID: {info['file_id']})...")
            size_bytes, sha256_hex, was_zip = download_and_extract_csv(
                session, info["url_download"], dest_path
            )
            origem_fmt = "ZIP -> CSV extraído" if was_zip else "CSV direto"
            print(
                f"[{year}] Concluído ({origem_fmt}) -> {rel_path} "
                f"({size_bytes / 1e6:.2f} MB | SHA-256: {sha256_hex[:12]}...)"
            )

            arquivos_meta[str(year)] = {
                "arquivo_local": rel_path,
                "referencia_portal": info["referencia"],
                "gdrive_file_id": info["file_id"],
                "url_download": info["url_download"],
                "formato_origem": origem_fmt,
                "tamanho_bytes": size_bytes,
                "sha256": sha256_hex,
                "baixado_em_utc": datetime.now(timezone.utc).isoformat(),
            }

    metadata = {
        "fonte": "Polícia Rodoviária Federal (PRF) — Dados Abertos (BAT / Acidentes por Ocorrência)",
        "pagina_oficial": PRF_PORTAL_URL,
        "atualizado_em_utc": datetime.now(timezone.utc).isoformat(),
        "arquivos": arquivos_meta,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Metadados salvos em: {METADATA_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baixa Dados Abertos da PRF (Acidentes por Ocorrência) para data/raw/."
    )
    parser.add_argument(
        "--anos",
        type=int,
        nargs="+",
        default=list(DEFAULT_YEARS),
        help="Anos para baixar (padrão: 2023 2024 2025).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Sobrescreve arquivos já presentes em data/raw/.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_prf_years(years=args.anos, force=args.force)
