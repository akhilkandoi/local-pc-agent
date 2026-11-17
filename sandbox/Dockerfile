# Tiny Linux image for the agent's read-only shell
FROM alpine:3.20
# Non-root user: even inside the container, commands have no admin rights
RUN adduser -D -u 1000 agent
USER agent
WORKDIR /home/agent