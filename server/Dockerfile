# Build context contains just the static Linux binary and unpacked model files.
FROM scratch
COPY --chmod=0555 tinyasr-server /tinyasr-server
WORKDIR /models
COPY --chmod=0444 zh.tzf silero_vad.onnx /models/
USER 1000:1000
ENTRYPOINT ["/tinyasr-server"]
