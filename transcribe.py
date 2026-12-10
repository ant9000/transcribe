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

    import os, sys, json
    if len(sys.argv) == 1:
        print(f"Usage: {os.path.basename(__file__)} audiofile [audiofile...]")
        sys.exit(1)

    audio = [a for a in sys.argv[1:] if os.path.isfile(a)]
    decoded = transcribe(audio)
    for f, t in zip(audio, decoded):
        base = os.path.splitext(f)[0]
        name = f"{base}.txt"
        counter = 0
        while os.path.exists(name):
            name = f"{base}_{counter}.txt"
            counter += 1
        with open(name, "w") as out:
            out.write(t)
        print(f"Wrote transcript of {f} to {name}.")
