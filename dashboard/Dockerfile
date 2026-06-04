FROM nginx:alpine

COPY index.html /usr/share/nginx/html/index.html

# Inject API_URL from environment at runtime
RUN echo 'server { \
  listen 3000; \
  location / { \
    root /usr/share/nginx/html; \
    index index.html; \
    add_header Access-Control-Allow-Origin *; \
  } \
}' > /etc/nginx/conf.d/default.conf

EXPOSE 3000
