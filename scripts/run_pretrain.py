import argparse
import numpy as np
import math
import os
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
from src.checkpoint import save_checkpoint, load_checkpoint
from src.dataset import PretrainedDataset
from src.model import NanoTransformer
from src.train import configure_optimizers, train_step, estimate_loss, generate_sample_text
from src.tokenizer import Tokenizer

def get_args():
    parser = argparse.ArgumentParser(description="Extended pre-training")
    parser.add_argument("--max_steps", type=int, default=20000, help="Total extended pre-training steps")
    parser.add_argument("--warmup_steps", type=int, default=1000, help="Steps for linear learning rate warmup")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1, help="Minimum learning rate ratio")
    parser.add_argument("--save_interval", type=int, default=2500, help="Steps between model checkpoints")
    parser.add_argument("--eval_interval", type=int, default=500, help="Steps between validation loss checks")

    return parser.parse_args()

def create_cosine_scheduler_with_warmup(optimizer: torch.optim.Optimizer,
                                        warmup_steps: int,
                                        max_steps: int,
                                        min_lr_ratio: float=0.1):
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer=optimizer, lr_lambda=lr_lambda)


def main():
    args = get_args()

    # 1. Hyperparameters & Configuration
    d_model = 512
    num_heads = 8
    num_layers = 6
    d_ff = 512
    max_len = 256
    dropout = 0.1

    batch_size = 32
    block_size = 256
    learning_rate = args.learning_rate
    min_lr_ratio = args.min_lr_ratio
    warmup_steps = args.warmup_steps
    weight_decay = 0.1
    betas = (0.9, 0.95)
    grad_clip = 0.5
    max_steps = args.max_steps
    eval_interval = args.eval_interval
    save_interval = args.save_interval

    temperature = 0.8
    top_k = 50
    top_p = 0.9

    global_step = 0
    loss_eval = 0.0

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    device_type = device

    print(f"Using device: {device}")

    # 2. Data Loading
    tokenizer = Tokenizer(model_name="gpt2")
    vocab_size = tokenizer.vocab_size

    train_data = PretrainedDataset(bin_path="data/processed/train.bin", block_size=block_size, dtype=np.uint16)
    val_data = PretrainedDataset(bin_path="data/processed/val.bin", block_size=block_size, dtype=np.uint16)

    train_dataloader = DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(dataset=val_data, batch_size=batch_size, shuffle=False)

    # 3. Model & Optimizer Initialization
    model = NanoTransformer(vocab_size=vocab_size,
                            d_model=d_model,
                            num_heads=num_heads,
                            num_layers=num_layers,
                            d_ff=d_ff,
                            max_len=max_len,
                            dropout=dropout
                            ).to(device)
    model.to(device)

    optimizer = configure_optimizers(model=model,
                                     weight_decay=weight_decay,
                                     learning_rate=learning_rate,
                                     betas=betas,
                                     device_type=device_type
                                     )

    lr_scheduler = create_cosine_scheduler_with_warmup(optimizer=optimizer,
                                                       warmup_steps=warmup_steps,
                                                       max_steps=max_steps,
                                                       min_lr_ratio=min_lr_ratio)

    checkpoint_path = "checkpoints/checkpoint_xx.pt"

    if os.path.exists(checkpoint_path):
        _, checkpoint = load_checkpoint(filepath=checkpoint_path,
                                     model=model,
                                     optimizer=optimizer,
                                     device=device
                                     )

        global_step = checkpoint['step']
        print(f"Resuming training from checkpoint {global_step}")

        global_step += 1

    # 4. Training Loop
    sample_input = "There once was a man"
    print(f"Sample input: {sample_input}")
    sample_input_tokens = torch.tensor(tokenizer.encode(text=sample_input),
                                       dtype=torch.long,
                                       device=device
                                       ).unsqueeze(0)

    model.train()

    while global_step < max_steps:
        for x, y in train_dataloader:
            if global_step >= max_steps:
                break

            x, y = x.to(device), y.to(device)
            loss = train_step(model=model,
                              optimizer=optimizer,
                              x=x,
                              y=y,
                              grad_clip=grad_clip,
                              device_type=device_type
                              )

            if math.isnan(loss) or math.isinf(loss):
                print(f"Warning: Encountered NaN/Inf loss at step {global_step}. Resetting to previous checkpoint.")

                last_checkpoint = global_step - (global_step % eval_interval) - 1

                if last_checkpoint < 0:
                    print(f"NaN/Inf loss occurred on {global_step} step before first checkpoint. Terminating. ")

                checkpoint_path = f"checkpoints/checkpoint_{last_checkpoint}.pt"

                if os.path.exists(checkpoint_path):
                    _, checkpoint = load_checkpoint(filepath=checkpoint_path,
                                                    model=model,
                                                    optimizer=optimizer,
                                                    device=device
                                                    )

                    global_step = checkpoint['step']
                    print(f"Resuming training from checkpoint {global_step}")

                for param_group in optimizer.param_groups:
                    param_group['lr'] *= 0.5
                    print(f"Reduced learning rate to {param_group['lr']}")

            if (global_step + 1) % eval_interval == 0:
                model.eval()
                loss_eval = estimate_loss(model=model,
                                          eval_dataloader=val_dataloader,
                                          device_type=device_type
                                          )
                model.train()

                print(f"Step: {global_step} | Train Loss: {loss:.4f} | Val Loss: {loss_eval:.4f}")

                sample_output_tokens = generate_sample_text(model=model,
                                                            prompt_tokens=sample_input_tokens,
                                                            max_new_tokens=30,
                                                            temperature=temperature,
                                                            top_k=top_k,
                                                            top_p=top_p,
                                                            device=device
                                                            )

                sample_output = tokenizer.decode(ids=sample_output_tokens[0])

                print(f"Sample output: {sample_output}")

            if (global_step + 1) % save_interval == 0:
                save_checkpoint(model=model,
                                optimizer=optimizer,
                                iteration=global_step,
                                val_loss=loss_eval,
                                filepath=f"checkpoints/checkpoint_{global_step}.pt",
                                model_args={"vocab_size": vocab_size,
                                            "d_model": d_model,
                                            "num_heads": num_heads,
                                            "num_layers": num_layers,
                                            "d_ff": d_ff,
                                            "max_len": max_len,
                                            "dropout": dropout}
                                )

            global_step += 1
            lr_scheduler.step()


if __name__ == "__main__":
    main()