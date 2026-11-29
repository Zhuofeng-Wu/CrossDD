"""Load CrossDD model weights or training checkpoints with strict validation."""
import torch

def load_weights(model, path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return checkpoint
