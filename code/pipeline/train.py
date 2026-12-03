"""
hand written and maintained training script. i dont fw argparse so these are the following hardcoded info:
- training data directory :29
- rounds to validate on   :132
- eval step increments    :165  
PREFERRED: run with python3 -m claude.plot_training, otherwise analysis is difficult
"""
import torch, torch.nn as nn
from pipeline.config import load_config
from pipeline.stim_preprocessing import load_tokens
import json, logging, random, time
from datetime import datetime
from pathlib import Path
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import argparse

# each training run gets its own folder under WORK_DIR: checkpoints, final model, train.log
WORK_DIR = "pipeline/data/train/"

def setup_logger(log_path: str) -> logging.Logger:
    log = logging.getLogger("train")
    log.setLevel(logging.INFO)
    log.handlers.clear()        # avoid duplicate lines if run_training() is called twice in one process
    fmt = logging.Formatter("%(asctime)s %(levelname)-8s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path)):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log

# data directory
DATA_DIR = "pipeline/data/2026-12-01_181320/"

# deep merge two dicts. so that .update() doesn't override base config naively
def deep_merge(base: dict, override: dict):
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out

# if wrapper passes config, update the base one, otherwise just use from config.py
def initialize_config(override_config: dict):
    cfg = load_config()
    if override_config is not None:
        cfg = deep_merge(cfg, override_config)
    t = cfg["training"]
    encoder_params = t["encoder"]

    return cfg, t, encoder_params

def create_encoder(encoder_params: dict, L: int):
    return nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**encoder_params),
            num_layers=L
            )   # consider norm_first if training unstable

# Decoder is the attention pipeline e2e
class Decoder(nn.Module):
    def __init__(self, d: int, encoder, n_features: int = 6):
        super().__init__()
        # embed into d_model dimensions. n_features = num features per token (6 with t, 5 without)
        self.embed = nn.Linear(n_features, d)
        # self-attention and MLP. default config: norm after included. normalized output fed to linear pooler
        self.encoder = encoder
        # pooling z = w^Tg + b is single logit for single memory experiment. V1 ONLY. in practice out_features=2; X and Z frame
        self.head = nn.Linear(d, 1)

    def forward(self, v): 
        x = self.encoder(self.embed(v))
        return self.head(x.mean(1)).squeeze(-1)


def get_elements(t, steps, encoder_params, LR, encoder, n_features=6):
    """Get the shit you need for training. Pass steps as param for setting scheduler config"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Decoder(d=encoder_params["d_model"], encoder=encoder, n_features=n_features).to(device) #changed from model = Decoder().to(device)
    # use AdamW as default. maybe we change this idk its pretty standard
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=t["weight_decay"])
    # warmup + either cosine or linear depending on config. linear default is arbitrary choice
    warmup_steps = max(1, int(t["warmup_ratio"]*steps))
    if t["lr_scheduler"] == "cosine":
        warmup = LinearLR(opt, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps)
        cosine = CosineAnnealingLR(opt, T_max=steps - warmup_steps)
        scheduler = SequentialLR(opt, schedulers=[warmup, cosine], milestones=[warmup_steps])
    else:
        warmup = LinearLR(opt, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps)
        linear = LinearLR(opt, start_factor=1.0, end_factor=1e-3, total_iters=steps - warmup_steps)
        scheduler = SequentialLR(opt, schedulers=[warmup, linear], milestones=[warmup_steps])

    loss_fn = nn.BCEWithLogitsLoss()

    return device, model, opt, scheduler, loss_fn

# define evaluate function to check progress during training. @torch.no_grad() blocks gradient computation to save memory since evaluate is an inference function
@torch.no_grad()
def evaluate(model: Decoder, loss_fn, v, y, log):
    model.eval()
    # loading all shots into memory causes OOM in large shot cases. fix: chunk validation tensor into batches of 10e3 and concatenate. 
    # after each chunk in the for loop runs, the memory is freed. torch.Tensor.split() is a view, no data copied into memory
    logits = torch.cat([model(xb) for xb in v.split(10000)])
    predictors = (logits > 0).float()           # (model(v) > 0) converts logits to predictor values. equivalent to sigmoid(model(v)) > 0.5.
    ler = (predictors != y).float().mean()    
    loss = loss_fn(logits, y.float())           # hand-calculate loss here to track per fixed round
    if not predictors.any():
        log.warning("EVAL: Model predicted all zero")
    return ler.item(), loss.item(), predictors.mean(), y.mean()

def save_checkpoint(t, model: Decoder, opt, scheduler, path, step):
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "sched": scheduler.state_dict(),
        "rng": torch.get_rng_state(),
        "config": json.dumps(t, indent=2, default=str),
    }, path)

# ======================= training loop ============================

def run_training(
        model_cfg=None, run_name=None, return_summary=False,       # params for hyperparam sweep code
        ds_to_resume_path=None, num_epochs=None, checkpoint=None,   # checkpoint override params - argparse
        include_t=True
    ):
    # bookkeeping
    start = time.time()
    start_time = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if run_name is not None:
        folder_name = f"{start_time}_{run_name}"
    else:
        folder_name = start_time
    save_path = str(Path(WORK_DIR) / folder_name) 
    Path(save_path).mkdir(parents=True, exist_ok=False) 
    log = setup_logger(save_path + "/train.log")
    log.info("\n===\nTRAINING RUN: %s", start_time)
    if ds_to_resume_path is not None and checkpoint is None:
        log.warning("warning: you are training a model from scratch! consider --checkpoint=<checkpoint_to_resume_from>")
    # actual training shit starts here
    if ds_to_resume_path is not None:
        log.info("LOADING DATA FOR CHECKPOINT RESUME: %s", ds_to_resume_path)
        data_dir = ds_to_resume_path
    else:
        data_dir = DATA_DIR
    # if model has LER >4% then predicting all zeros is more accurate.
    # we might need more epochs to train it not to just predict only zeros
    log.info("training data from %s", data_dir)
    cfg, t, encoder_params = initialize_config(model_cfg)
    seed = cfg["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    L = t["num_layers"]
    LR = t["lr"]
    if num_epochs is None:
        log.info("using epoch count from config")
        E = t["num_epochs"]
    else:
        log.info("using custom epoch override: %d", num_epochs)
        E = num_epochs
    B = t["batch_size"]
    encoder = create_encoder(encoder_params, L)

    current_training_cfg = dict(t) # added
    current_training_cfg["seed"] = cfg["seed"]
    current_training_cfg["include_t"] = include_t     # test.py / seed_compare read this to rebuild the same tokens

    t_cfg = json.dumps(current_training_cfg, indent=2, default=str) 
    log.info("TRAINING CONFIG: \n%s", t_cfg)
            
    # global step counter
    num_steps = 0
    # load training data and unpack rounds in fixed batch sizes
    # assume working dir is code/ and data is fixed under pipeline/data/{day}/train
    r_min, r_max = cfg["rounds"]
    batches = {r: load_tokens(data_dir, "train", r, include_t=include_t) for r in range(r_min, r_max + 1)}
    chunks = [(r, xs, ys) for r, (X, y) in batches.items() for xs, ys in zip(X.split(B), y.split(B))]
    total_steps = E * len(chunks)
    n_features = batches[r_min][0].shape[-1]
    device, model, opt, scheduler, loss_fn = get_elements(t, total_steps, encoder_params, LR, encoder, n_features)
    # load checkpoint if arg is passed in
    if checkpoint is not None:
        c = torch.load(checkpoint, map_location=device)
        model.load_state_dict(c["model"])
        log.info("resumed weights from %s (step %d)", checkpoint, c["step"])

    # load eval data
    lers = {}
    losses = {}
    eval_data = {}
    eval_rounds = [3, 5, 7, 10]
    for r in eval_rounds:
        lers[r] = []
        losses[r] = []
        # validate on base data. for fine tuning case specifically. could be changed depending on curriculum
        Xv, yv = load_tokens(DATA_DIR, "val", r, include_t=include_t)
        Xv, yv = Xv.to(device), yv.to(device)
        eval_data[r] = (Xv, yv)

    best_metrics = None
    # running train loss per round count since the last validate() 
    train_sum = {r: 0.0 for r in batches}
    train_n = {r: 0 for r in batches}

    def validate(step):
        nonlocal best_metrics
        metrics = {"step": step, "lers": {}, "losses": {}, "train_losses": {}}
        log.info("entering eval at steps=%d", step)
        for r in eval_rounds:
            Xv, yv = eval_data[r]
            ler, loss_eval, pred_mean, y_mean = evaluate(model, loss_fn, Xv, yv, log)
            train_loss = float(train_sum[r] / train_n[r]) if train_n[r] else float("nan")
            metrics["train_losses"][r] = train_loss
            log.info("r= %d, LER=%.4g, loss=%.4g, train_loss=%.4g (%d batches), predictor_mean=%.4g, true_mean=%0.4g",
                     r, ler, loss_eval, train_loss, train_n[r], pred_mean, y_mean)
            if ler > 0.5:
                log.warning("High LER detected")
            lers[r].append(ler)
            losses[r].append(loss_eval)
            metrics["lers"][r] = ler
            metrics["losses"][r] = loss_eval
        # Give each round count equal weight when selecting a checkpoint.
        metrics["mean_val_loss"] = sum(metrics["losses"].values()) / len(eval_rounds)
        if best_metrics is None or metrics["mean_val_loss"] < best_metrics["mean_val_loss"]:
            best_metrics = metrics
            save_checkpoint(current_training_cfg, model, opt, scheduler, save_path + '/best_model', step)
            log.info("Saved best_model at step %d | mean validation loss=%.6g", step, metrics["mean_val_loss"])
        for r in batches:
            train_sum[r], train_n[r] = 0.0, 0
        return metrics

    # epoch outer loop
    for epoch in range(E):
        log.info("Beginning epoch %s", epoch+1)
        # shuffle the chunks to randomize train order
        random.shuffle(chunks)

        # inner loop over all round groups
        for i, (rt, Xt, yt) in enumerate(chunks):
            model.train()
            Xt, yt = Xt.to(device), yt.to(device)
            loss = loss_fn(model(Xt), yt.float())
            train_sum[rt] += loss.detach()      
            train_n[rt] += 1
            opt.zero_grad()
            loss.backward()
            # normalize gradients
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step() # update weights
            scheduler.step() # update lr

            # every 100 steps, run evaluate()
            step_inc = 100 if cfg["dataset"]["train_val_shots"] <= 1e6 else 1000
            if i % step_inc == 0:
                validate(num_steps + i + 1)
        # save checkpoint at each epoch
        num_steps += len(chunks)
        log.info("saving checkpoint for epoch %d", epoch+1)
        # don't need to save checkpoint for last epoch
        if epoch != E - 1: save_checkpoint(current_training_cfg, model, opt, scheduler, save_path + f"/e{epoch:02d}", num_steps)

    # Always evaluate the final weights, even if training ends between checks.
    log.info("Final validation")
    final_metrics = validate(num_steps)
    summary = {"best": best_metrics, "final": final_metrics, "output_dir": save_path}
    Path(save_path, "validation_summary.json").write_text(json.dumps(summary, indent=2))

    model_path = save_path + "/model"
    end = time.time()
    log.info(f"TRAINING FINISHED | elapsed: {end - start}s")
    log.info("Saving model to %s\n", model_path)
    save_checkpoint(current_training_cfg, model, opt, scheduler, model_path, num_steps)
    # return data for analysis
    if return_summary:
        return lers, losses, total_steps, summary
    return lers, losses, total_steps
            
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", action="store_true", help="resume from checkpoint")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-t", action="store_true")
    args = parser.parse_args()
    r = args.resume
    ds = args.dataset
    num_epochs = args.epochs
    checkpoint = args.checkpoint
    no_t = args.no_t
    # doing this so that u dont have to always pass an arg to include t token. yes this is shitty code fuck it idc
    include_t = False if no_t else True

    if ds is None and not r:
        run_training(num_epochs=num_epochs, include_t=include_t)
    elif ds and r:
        run_training(ds_to_resume_path=ds, num_epochs=num_epochs, checkpoint=checkpoint, include_t=include_t)
    else:
        raise RuntimeError("--resume and --dataset must be passed together with valid args")