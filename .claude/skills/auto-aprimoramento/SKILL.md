---
name: auto-aprimoramento
description: Registra erros recorrentes, armadilhas de ambiente e correções não triviais em memoria/APRENDIZADOS.md e promove regras preventivas. Use ao fim de tarefas com loop de verificação que falhou, ou quando um erro se repete.
---

# Auto-aprimoramento

## Procedimento
1. **Registrar** em `memoria/APRENDIZADOS.md` (uma entrada, 4 linhas):
   `### AAAA-MM-DD título` / Sintoma / Causa raiz / Correção validada (comando que passou).
2. **Deduplicar**: se a entrada já existe, incrementar `Ocorrências: N` em vez de criar outra.
3. **Promover** (só se N ≥ 2 ou o erro custou > 1 iteração):
   - regra geral de repo → seção do `CLAUDE.md` ou `docs/`;
   - regra de domínio → checklist abaixo, ou nova `.claude/skills/<nome>/SKILL.md` curta;
   - nunca duplicar o mesmo texto em dois lugares; apontar com link.
4. **Enxugar**: apagar entradas obsoletas; manter esta skill < 60 linhas.

## Checklist preventivo
- CUDA: `uv run --no-sync`; `uv run` puro troca torch para CPU.
- Testes pesados/GUI: um executor por vez (carga paralela causa timeout).
- `.py` editado: header Version/Update, `README.md` data, help `.md`/`.html`.
- Arquivo ≥ 20 MiB não entra no git.
- `getpixelvideo.py` (~20 000 linhas): editar por trecho, nunca reler inteiro.
