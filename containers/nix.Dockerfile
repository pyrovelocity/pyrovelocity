ARG GIT_REF=520-sum
FROM ghcr.io/pyrovelocity/pyrovelocity:$GIT_REF

COPY . /root/pyrovelocity
