import os
import torch
import torch.nn as nn
from pathlib import Path
from src.model import NanoTransformer
from src.checkpoint import save_checkpoint, load_checkpoint


def test_checkpoint_roundtrip(tmp_path):
    """Verifies that saving and loading a checkpoint preserves model weights, optimizer state, and metadata exactly."""
    model = NanoTransformer(vocab_size=512)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer_state = optimizer.state_dict()["state"]
    step = 10
    loss = -1e4

    # Save checkpoint using save_checkpoint
    save_checkpoint(model=model, optimizer=optimizer, filepath=tmp_path/"checkpoint.pt", iteration=step, val_loss=loss)

    # Instantiate a fresh model/optimizer and load the checkpoint
    model_new = NanoTransformer(vocab_size=512)
    optimizer_new = torch.optim.AdamW(model_new.parameters(), lr=1e-3)
    optimizer_new_state = optimizer_new.state_dict()["state"]

    _, checkpoint = load_checkpoint(filepath=tmp_path/"checkpoint.pt", model = model_new, optimizer = optimizer_new)

    # Assert model weights match and iteration/val_loss metadata are recovered correctly
    for key in model.state_dict():
        assert torch.equal(model_new.state_dict()[key], model.state_dict()[key])
    assert optimizer_state.keys() == optimizer_new_state.keys()
    for param_id in optimizer_state:
        for key, val in optimizer_state[param_id].items():
            if torch.is_tensor(val):
                assert torch.equal(optimizer_new_state[param_id][key], val)
            else:
                assert optimizer_new_state[param_id][key] == val
    assert checkpoint['step'] == step
    assert checkpoint['loss'] == loss