import json
import math
import sys
import wave

# Reserve stdout for the protocol, including during import and model loading.
output = sys.stdout
sys.stdout = sys.stderr


def sanitize(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    return value


def send(value):
    print(json.dumps(sanitize(value), allow_nan=False), file=output, flush=True)


def load_audio(path):
    """Decode canonical WAVs here, because mlx_whisper spawns ffmpeg for every path."""
    try:
        import numpy

        with wave.open(path, "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                return path
            pcm = wav.readframes(wav.getnframes())
        return numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32) / 32768.0
    except (ImportError, EOFError, wave.Error):
        return path


def run(request):
    # Imported on first use, so a failed import is an ordinary framed error.
    import mlx_whisper

    warmup = request.get("op") == "warmup"
    if warmup:
        import numpy

        audio = numpy.zeros(1600, dtype=numpy.float32)
    else:
        audio = load_audio(request["path"])
    # mlx_whisper.transcribe caches the model by repository in this process.
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=sys.argv[1],
        temperature=request.get("temperature", 0.0),
        initial_prompt=request.get("prompt"),
        language=request.get("language"),
        condition_on_previous_text=False,
        verbose=None,
    )
    return {"ok": True} if warmup else result


for line in sys.stdin:
    request_id = None
    try:
        request = json.loads(line)
        request_id = request["id"]
        send({**run(request), "id": request_id})
    except Exception as error:
        send({"id": request_id, "error": f"{type(error).__name__}: {error}"})
