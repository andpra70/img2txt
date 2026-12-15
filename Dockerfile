FROM nginxinc/nginx-unprivileged:1.27-alpine
COPY docker/nginx.conf /etc/nginx/nginx.conf
COPY web/ /usr/share/nginx/html/
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=10 \
  CMD wget --quiet --spider http://127.0.0.1:8080/healthz || exit 1
