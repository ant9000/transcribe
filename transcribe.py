#!/usr/bin/env python3

def transcribe(audio, fast=True, tstamp=False):
    """
    Parameters:
       - audio   one or more urls or filenames with audio to transcribe
       - fast    bool: use cohere-transcribe-2.0-nano if true, else cohere-transcribe-2.0
       - tstamp  bool: return timestamped words together with transcription

    Requirements:
      pip install "transformers[torch,audio] @ git+https://github.com/huggingface/transformers"

    Optional (needed for handling more input formats):
      pip install "torchcodec >= 0.3.0"
    """
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    model_id = "CohereLabs/cohere-transcribe-2.0"
    if fast:
        model_id += "-nano"

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")
    inputs = processor.apply_transcription_request(audio, language=None).to(model.device, dtype=model.dtype)
    outputs = model.generate(**inputs, return_alignment_logits=True)
    transcripts = processor.decode(outputs.sequences, skip_special_tokens=True)

    if not tstamp:
        return transcripts

    timestamps = processor.align_word_timestamps(
        transcripts, outputs.alignment_logits, inputs["attention_mask"], language=None, audio_chunk_index=inputs["audio_chunk_index"]
    )
    return timestamps

if __name__ == "__main__":

    import argparse, os, sys, json

    parser = argparse.ArgumentParser(description="Fast audio transcriber tool")
    parser.add_argument("-a", "--accurate", dest="fast", action="store_false", help="use a larger and more accurate model")
    parser.add_argument("-t", "--timestamp", action="store_true", help="also generate word by word timestamps")
    parser.add_argument('audiofile', nargs='+')
    args = parser.parse_args()

    missing = []
    for audiofile in args.audiofile:
        if not os.path.isfile(audiofile):
            missing.append(audiofile)
    if missing:
        print("Not existing: {', '.join(missing)}")
        sys.exit(1)

    decoded = transcribe(args.audiofile, args.fast, args.timestamp)
    ext = args.timestamp and "json" or "txt"
    for a, t in zip(args.audiofile, decoded):
        base = os.path.splitext(a)[0]
        name = f"{base}.{ext}"
        counter = 0
        while os.path.exists(name):
            name = f"{base}_{counter}.{ext}"
            counter += 1
        with open(name, "w") as out:
            if args.timestamp:
                out.write(json.dumps(t))
            else:
                out.write(t)
        print(f"Wrote transcript of {a} to {name}.")
