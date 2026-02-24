import io
import os
import sys
from typing import Any, cast

import numpy as np
import torch
from transformers import AutoProcessor, DacModel


# ==========================================================
# STUDENT RESEARCH CODE: DAC integration
# ==========================================================

_DAC_MODEL: Any = None
_DAC_PROCESSOR: Any = None
_DAC_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_dac():
    global _DAC_MODEL, _DAC_PROCESSOR
    if _DAC_MODEL is None or _DAC_PROCESSOR is None:
        _DAC_MODEL = DacModel.from_pretrained("descript/dac_16khz")
        _DAC_MODEL = _DAC_MODEL.to(_DAC_DEVICE)
        _DAC_MODEL.eval()
        _DAC_PROCESSOR = AutoProcessor.from_pretrained("descript/dac_16khz")
    return _DAC_MODEL, _DAC_PROCESSOR


def my_encoder_logic(audio_frame):
    """
    INPUT: audio_frame (NumPy array, dtype=int16)
    OUTPUT: compressed_bytes (bytes)

    --------------------------------
    Example Neural Codec Logic (Commented Out):
    ----------------------------------------
    # [STEP 1] Normalize to [-1.0, 1.0]
    # x = audio_frame.astype(np.float32) / 32768.0

    # [STEP 2] Neural Inference
    # tensor_in = torch.from_numpy(x).to(device)
    # with torch.no_grad():
    # compressed_tokens = model.encode(tensor_in)

    # [STEP 3] Convert to Bytes for transport
    # return compressed_tokens.cpu().numpy().tobytes()
    """

    # Encoding Logic:
    # ----------------------------
    # Start your implementation below
    model, processor = _get_dac()

    audio_float = audio_frame.astype(np.float32) / 32768.0
    inputs = processor(raw_audio=audio_float, sampling_rate=16000, return_tensors="pt").to(_DAC_DEVICE)

    with torch.no_grad():
        encoder_outputs = model.encode(inputs["input_values"], return_dict=True)
        audio_codes = cast(Any, encoder_outputs).audio_codes

    codes_np = audio_codes.squeeze(0).detach().cpu().numpy().astype(np.int16, copy=False)
    ndim = np.array([codes_np.ndim], dtype=np.int32)
    shape = np.array(codes_np.shape, dtype=np.int32)
    compressed = ndim.tobytes() + shape.tobytes() + codes_np.tobytes()
    
    # Stop your implementation here
    # ------------------

    return compressed


def my_decoder_logic(compressed_bytes):
    """
    INPUT: compressed_bytes (bytes)
    OUTPUT: audio_frame (NumPy array, dtype=int16)

    ----------------------------------------
    Example Neural Decodec Logic (Commented Out):
    ----------------------------------------
    # [STEP 1] Convert bytes back to Tensor/Array
    # tokens = np.frombuffer(compressed_bytes, dtype=np.int16)

    # [STEP 2] Neural Reconstruction
    # with torch.no_grad():
    # reconstructed_float = model.decode(tokens)

    # [STEP 3] Denormalize and cast back to PCM
    # pcm = (reconstructed_float * 32767.0).astype(np.int16)
    """

    # AudioDec Decoding Logic:
    # ----------------------------
    # Start your implementation below
    model, _processor = _get_dac()

    ndim = int(np.frombuffer(compressed_bytes[:4], dtype=np.int32)[0])
    shape_start = 4
    shape_end = shape_start + (ndim * 4)
    codes_shape = tuple(np.frombuffer(compressed_bytes[shape_start:shape_end], dtype=np.int32))
    codes_data = np.frombuffer(compressed_bytes[shape_end:], dtype=np.int16)
    codes_np = codes_data.reshape(codes_shape)

    audio_codes = torch.from_numpy(codes_np.astype(np.int64, copy=False)).unsqueeze(0).to(_DAC_DEVICE)

    with torch.no_grad():
        decoder_outputs = model.decode(audio_codes=audio_codes, return_dict=True)
        audio_reconstructed = cast(Any, decoder_outputs).audio_values

    audio_float = audio_reconstructed.squeeze().detach().cpu().numpy()
    audio_float = np.clip(audio_float, -1.0, 1.0)
    audio_frame = (audio_float * 32767.0).astype(np.int16)
    
    # Stop your implementation here
    # ---------------------------

    return audio_frame


# --- ALGORITHMIC DELAY ---
# Keep 0.0 unless you want to report a specific fixed lookahead.
LOOKAHEAD_MS = 0.0
