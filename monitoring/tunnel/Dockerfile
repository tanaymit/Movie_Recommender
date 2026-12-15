# SSH tunnel to the course Kafka broker. The private key is bind-mounted at
# runtime (KAFKA_TUNNEL_KEY in monitoring/.env), never baked into the image.
FROM alpine:3.22.1

RUN apk add --no-cache openssh-client netcat-openbsd tini

# ssh refuses to run for a uid without a passwd entry, and the key file is
# mode 600, so the container user must have the key owner's uid.
ARG TUNNEL_UID=1002
ARG TUNNEL_GID=1002
RUN addgroup -g "${TUNNEL_GID}" tunnel && \
    adduser -D -u "${TUNNEL_UID}" -G tunnel -h /home/tunnel tunnel

COPY monitoring/tunnel/entrypoint.sh /usr/local/bin/tunnel-entrypoint
RUN chmod 0755 /usr/local/bin/tunnel-entrypoint

USER tunnel
HEALTHCHECK --interval=20s --timeout=5s --start-period=20s --retries=3 \
  CMD nc -z 127.0.0.1 9092 || exit 1

ENTRYPOINT ["/sbin/tini", "--", "/usr/local/bin/tunnel-entrypoint"]
