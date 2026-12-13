#!/bin/bash
# Run the committed submission the way the validator's P1 runner does: the pinned engine image on the downloaded model,
# and the pinned sandbox image on the downloaded artifact with the validator's container flags (read-only, no caps, uid 65534, no internet).
cd /workspace/sn129
SANDBOX=ghcr.io/microtensor-io/sandbox:1@sha256:96662aebd4c327e16a9e308a92fb738be2b385e7a528761a74386c07e7a0fcc5
chmod -R a+rX work/dl_art
./engine.sh /workspace/sn129/work/dl_slm
docker pull -q $SANDBOX 2>&1 | tail -1
docker rm -f mt-run-test >/dev/null 2>&1; docker network rm mt-test >/dev/null 2>&1
docker network create --internal mt-test >/dev/null
GW=$(docker network inspect mt-test --format '{{(index .IPAM.Config 0).Gateway}}'); echo "gateway $GW"
for p in $(pgrep -f "gw_shi[m].py"); do kill $p; done
source venv/bin/activate; (nohup python gw_shim.py http://127.0.0.1:8000 9000 0.0.0.0 > work/shim.log 2>&1 &); sleep 3
docker run -d --name mt-run-test --network mt-test --init -e MT_PORT=8080 -e MT_SLM_URL=http://$GW:9000/slm -e MT_ROUTER_URL=http://$GW:9000/router \
  -e MT_TOOLS_URL=http://$GW:9000 -e MT_RELAY_URL=http://$GW:9000/relay -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -v /workspace/sn129/work/dl_art:/artifact:ro --tmpfs /tmp:rw,noexec,nosuid,size=256m --cpus 4 --memory 8g --memory-swap 8g --pids-limit 256 --ulimit nproc=256 \
  --read-only --cap-drop ALL --security-opt no-new-privileges --sysctl net.ipv6.conf.all.disable_ipv6=1 --dns 0.0.0.0 --ipc none --user 65534:65534 \
  $SANDBOX python /artifact/main.py | cut -c1-12
sleep 12
docker ps -a -f name=mt-run-test --format '{{.Status}}'; docker logs --tail 15 mt-run-test 2>&1 | cut -c1-200
IP=$(docker inspect mt-run-test --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}'); echo "container $IP"
docker exec mt-run-test python -c "import sys,fastapi,uvicorn,httpx,pydantic,sqlglot;print('python',sys.version.split()[0],'fastapi',fastapi.__version__,'uvicorn',uvicorn.__version__,'httpx',httpx.__version__,'pydantic',pydantic.__version__,'sqlglot',sqlglot.__version__)"
docker exec mt-run-test python -c "
import urllib.request
try: urllib.request.urlopen('http://1.1.1.1', timeout=4); print('internet: REACHABLE')
except Exception as e: print('internet: blocked (', type(e).__name__, ')')"
export DOCPARSE_DATA=/workspace/sn129/data
python e2e.py http://$IP:8080 ${1:-file_004,file_001,file_002,file_012,file_008} train/out/sys_step9997.jsonl 2>&1 | grep -v Warning
docker logs --tail 5 mt-run-test 2>&1 | cut -c1-200
docker stats --no-stream --format '{{.Name}} mem {{.MemUsage}} pids {{.PIDs}}' mt-run-test
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
echo P1_DONE
