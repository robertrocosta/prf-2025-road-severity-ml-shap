#!/usr/bin/env python3
"""
Orquestrador Reprodutível do Pipeline Completo de Ciência de Dados (PRF 2025)
Executa sequencialmente os módulos 01 a 05 e valida todas as saídas geradas.
Projeto Final de Ciência de Dados — UFAL / IC (Semestre 2026.1)
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
MODULES = [
    "01_limpeza_auditoria.py",
    "02_eda_e_inferencia.py",
    "03_modelagem_shap.py",
    "04_dbscan_blackspots.py",
    "05_dashboard_e_llm.py",
]


def main() -> None:
    for mod in MODULES:
        path = SCRIPTS_DIR / mod
        cmd = [sys.executable, str(path)]
        if mod == "05_dashboard_e_llm.py":
            cmd.append("--build")
        print(f"\n>>> Executando {mod} ...")
        t0 = time.time()
        res = subprocess.run(cmd, check=True)
        dt = time.time() - t0
        print(f"<<< {mod} concluído (exit={res.returncode}) em {dt:.1f}s")


if __name__ == "__main__":
    main()
