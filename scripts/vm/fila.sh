#!/usr/bin/env bash
# Fila de jobs da GPU na VM: um atrás do outro (a GPU aceita um processo por vez), com retomada.
#   nohup setsid bash scripts/vm/fila.sh > /dev/null 2>&1 &     # começa ou CONTINUA a fila (é o único comando)
#   tail -f reports/fila/fila.log                               # o que terminou, o que roda agora
# A fila é reports/fila/fila.txt, uma linha por job: nome | comando
#   exp-003 | CONFIG=configs/train/exp003.yaml RESUME=1 bash scripts/train/sft_vm.sh
# O arquivo é relido depois de cada job: dá para acrescentar linhas com a fila rodando. Linha com # é ignorada.
# Fim de cada job: reports/fila/<nome>.ok, ou <nome>.erro com o código (a fila segue para o próximo).
# O time divide a mesma máquina: antes de cada job, a fila espera quem estiver usando a GPU a partir de outra pasta,
# e deixa em ~/GPU_EM_USO.txt o que ela está rodando.
# Com DEPOIS=../lumi-yago, ela só começa quando a fila daquela pasta não tiver mais nenhum job pendente.
# O servidor desliga às 00:00 e às 12:00: religue e rode o comando de cima. Job com .ok é pulado; o que caiu no
# meio roda de novo, e por isso todo comando da fila precisa saber retomar. Para repetir um .erro, apague o arquivo.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # a pasta do projeto é a de quem chamou: cada pessoa tem a sua
mkdir -p reports/fila
AVISO="$HOME/GPU_EM_USO.txt"
FILA="${FILA:-reports/fila/fila.txt}"
LOG=reports/fila/fila.log
exec 9> reports/fila/.trava
flock -n 9 || { echo "já existe uma fila rodando (reports/fila/.trava)"; exit 3; }
diz() { echo "[$(TZ=America/Sao_Paulo date '+%d/%m %H:%M:%S')] $*" >> "$LOG"; }

proximo() {  # primeiro job sem .ok nem .erro
  local nome comando
  while IFS='|' read -r nome comando || [ -n "$nome" ]; do
    nome="$(echo "$nome" | xargs)"
    case "$nome" in ''|\#*) continue ;; esac
    [[ $nome =~ ^[A-Za-z0-9._-]+$ ]] || { diz "nome de job inválido: $nome"; continue; }
    if [ ! -e "reports/fila/$nome.ok" ] && [ ! -e "reports/fila/$nome.erro" ]; then
      printf '%s|%s' "$nome" "$comando"
      return 0
    fi
  done < "$FILA"
  return 1
}

outro_job() {  # job de treino, geração ou avaliação rodando a partir de outra pasta (a VM não tem ps)
  local p comando
  for p in /proc/[0-9]*; do
    [ "$(readlink "$p/cwd" 2>/dev/null)" = "$PWD" ] && continue
    comando="$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)"
    case "$comando" in
      *"-m src.train."*|*"-m src.eval.run"*|*"-m src.infer.predict"*|*"-m src.data."*|*"vmlib.py watch"*)
        printf 'pid %s: %s' "${p#/proc/}" "${comando:0:110}"; return 0 ;;
    esac
  done
  return 1
}

esperar_a_gpu() {
  local quem avisou=""
  while quem="$(outro_job)"; do
    [ -n "$avisou" ] || diz "espero a GPU: $quem"
    avisou=1
    sleep "${ESPERA:-60}"
  done
}

if [ -n "${DEPOIS:-}" ]; then
  [ -e "$DEPOIS/$FILA" ] || { diz "não achei $DEPOIS/$FILA"; exit 4; }
  diz "espero a fila de $DEPOIS terminar"
  while (cd "$DEPOIS" && LOG=/dev/null && proximo > /dev/null); do sleep "${ESPERA:-60}"; done
fi
diz "fila começou"
trap 'rm -f "$AVISO"' EXIT
while job="$(proximo)"; do
  esperar_a_gpu
  nome="${job%%|*}"; comando="${job#*|}"
  echo "$nome desde $(TZ=America/Sao_Paulo date '+%d/%m %H:%M'), fila de $PWD (scripts/vm/fila.sh)" > "$AVISO"
  diz "começa $nome:$comando"
  inicio=$SECONDS
  bash -c "$comando" >> "reports/fila/$nome.log" 2>&1 < /dev/null 9>&-
  codigo=$?
  minutos=$(( (SECONDS - inicio) / 60 ))
  if [ $codigo -eq 0 ]; then
    touch "reports/fila/$nome.ok"; diz "ok     $nome ($minutos min)"
  else
    echo "$codigo" > "reports/fila/$nome.erro"; diz "ERRO   $nome (código $codigo, $minutos min): veja reports/fila/$nome.log"
  fi
  rm -f "$AVISO"
done
diz "fila vazia"
