# Llama chat container image

This builds a container image using nginx to server the statis Llama chat application.
Main use case is to run the UI detached from any llama-server backend, and with ease.

Environemnt variables SERVER_URL and SERVER_PATH can be passed to the container at run-time
to point the webUI to the appropriate llama-server backend (<proto>://<SERVER_URL><SERVER_PATH>).

For example, if llama-server runs on remote host 10.1.1.1 without TLS, and is behind a reverse-proxy, under
sub-path /llama, one should set SERVER_URL to `http://10.1.1.1` and SERVER_PATH to `/llama`

## Build

```sh
docker build -t llama-chat-ui -f ui/container/Dockerfile .
```

## Run

```sh
docker run --rm -p 8080:80 -e SERVER_URL=http://host.docker.internal:9931 llama-chat-ui
```
