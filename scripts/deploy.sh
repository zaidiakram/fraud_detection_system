#!/bin/bash
IMAGE="dockzen001/fraud-app:latest"
echo "Pulling $IMAGE"
docker pull $IMAGE
docker stop fraud-app 2>/dev/null
docker rm fraud-app 2>/dev/null
docker run -d --name fraud-app -p 8501:8501 --restart unless-stopped $IMAGE
sleep 10
curl -s http://localhost:8501/_stcore/health && echo " OK" || echo " FAIL"