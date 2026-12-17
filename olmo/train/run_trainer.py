"""Run this script with 'torchrun'."""

import inspect
import logging
import os
import re
import signal
import socket
import sys
import time
from datetime import datetime
from os.path import join
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from omegaconf import OmegaConf

from olmo.exceptions import OLMoCliError, OLMoConfigurationError
from olmo.io import file_exists, write_file
from olmo.torch_util import (
    barrier,
    get_global_rank,
    get_local_rank,
    get_world_size,
    peak_gpu_memory,
    seed_all,
    freeze_module,
    DDPWrapper,
)
from olmo.train.checkpointer import Checkpointer, load_model_state_unsharded, is_unsharded_checkoint
from olmo.train.distributed_checkpointing import load_model_and_optim_state
from olmo.train.trainer import Trainer, BeakerLogger, wandb
from olmo.train.trainer_config import TrainConfig, RuntimeData
from olmo.util import (
    clean_opt,
    log_extra_field,
    prepare_torchrun_environment,
)

log = logging.getLogger("train")


def run_trainer(cfg: TrainConfig) -> None:
    if cfg.run_name is None:
        log_extra_field("run_name", cfg.run_name)

    # Additional environment setup
    torch.cuda.set_device(f"cuda:{get_local_rank()}")
    device = torch.device("cuda")
    seed_all(cfg.seed)
    barrier()

    # Display the configuration.
    if get_global_rank() == 0:
        log.info("Configuration:")
        log.info(cfg)

    # Figure out what checkpoint we are starting from, if any
    start_from = None
    reset_opt, reset_train = False, False
    is_resuming = False
    if cfg.allow_resume and cfg.save_folder:
        # Check if there is a checkpoint for us to resume from in our save folder, in which
        # case we ignore `cfg.load_from` and use it
        try:
            lastest_checkpoint = Checkpointer.latest_checkpoint(cfg.save_folder)
        except FileNotFoundError:
            lastest_checkpoint = None
        if lastest_checkpoint:
            log.info(f"Resuming from {lastest_checkpoint}")
            if get_global_rank() == 0:
                try:
                    saved_config: TrainConfig = TrainConfig.load(join(cfg.save_folder, "config.yaml"))
                    if saved_config.model != cfg.model:
                        log.warning("Model config does not match the one resuming from")
                    if saved_config.optimizer != cfg.optimizer:
                        log.warning("Optimizer config does not match the one resuming from")
                    if saved_config.data != cfg.data:
                        log.warning("Data config does not match the one resuming from")
                except Exception as e:
                    log.warning(f"Unable to load saved train config to check for config changes: {e}")
            start_from = str(lastest_checkpoint)
            reset_opt, reset_train = False, False
            is_resuming = True
        else:
            log.info("Not resuming since no latest checkpoint found")

    if start_from is None and cfg.load_path:
        start_from = cfg.load_path
        reset_train, reset_opt = cfg.reset_trainer_state, cfg.reset_optimizer_state
    elif start_from is None and cfg.initial_model_checkpoint is not None:
        start_from = cfg.initial_model_checkpoint
        reset_train, reset_opt = True, True
    start_from_unsharded = start_from and is_unsharded_checkoint(start_from)
    if start_from_unsharded:
        assert reset_opt and reset_train, "Unshared checkpoints do not support optim/train state loading"

    # Fail fast if we would be overwriting another save directory
    if not cfg.dry_run and not is_resuming and not cfg.save_overwrite and cfg.save_folder:
        save_path = join(cfg.save_folder, "config.yaml")
        if file_exists(save_path):
            raise OLMoConfigurationError(f"{save_path} already exists, use --save_overwrite to overwrite")

    barrier()

    # Init the model
    model_cfg = cfg.model
    with torch.device("meta"):
        olmo_model = model_cfg.build_model()

    # Freeze parameters depending on what we are tuning
    if not cfg.ft_connector:
        log.info(f"Freezing connector")
        for param in olmo_model.get_connector_parameters():
            param.requires_grad = False
    if not cfg.ft_vit:
        log.info(f"Freezing vision backbone")
        for param in olmo_model.get_vit_parameters():
            param.requires_grad = False
    if not cfg.ft_llm:
        log.info(f"Freezing LLM")
        for param in olmo_model.get_llm_parameters():
            param.requires_grad = False
    elif cfg.ft_embedding != "all":
        freeze_wte, freeze_out, freeze_ln_f = True, True, True
        if cfg.ft_embedding == "ln_f":
            freeze_ln_f = False
        elif cfg.ft_embedding == "lm_head":
            freeze_ln_f = False
            freeze_out = False
        elif cfg.ft_embedding == "wte":
            freeze_wte = False
        else:
            raise NotImplementedError(cfg.fsdp)
        if freeze_ln_f:
            log.info(f"Freezing LLM: ln_f")
            freeze_module(olmo_model.transformer.ln_f)
        if freeze_out and hasattr(olmo_model.transformer, "ff_out"):
            log.info(f"Freezing LLM: ff_out")
            freeze_module(olmo_model.transformer.ff_out)
        if freeze_wte:
            log.info(f"Freezing LLM: wte")
            olmo_model.transformer.wte.embedding.requires_grad = False

    # Do some other model setup
    if cfg.activation_checkpointing:
        olmo_model.apply_activation_checkpointing()
    # Do this now so the compiler doesn't get confused due to cache modifications
    olmo_model.warmup_cache(device)

    if cfg.compile:
        olmo_model.apply_compile(**cfg.compile.compile_args())

    if cfg.ddp:
        log.info("Wrapping model with DDP...")
        olmo_model.to_empty(device=device)
        if start_from is None:
            olmo_model.reset_with_pretrained_weights()
        elif cfg.reset_parameters:
            olmo_model.reset_parameters()
        fsdp_model = DDPWrapper(
            olmo_model, device_ids=[get_local_rank()],
            broadcast_buffers=False,
            static_graph=cfg.ddp.static_graph,
            skip_all_reduce_unused_params=cfg.ddp.skip_all_reduce_unused_params,
            find_unused_parameters=cfg.ddp.find_unused_parameters
        )
    elif cfg.fsdp and not cfg.fsdp.fsdp2:
        raise NotImplementedError()
    elif cfg.fsdp.fsdp2:
        log.info("Wrapping model with FSDP2...")
        fsdp2_args = cfg.fsdp.get_fsd2_args(cfg.autocast_precision)
        if "vit_mesh" in fsdp2_args:
            params = inspect.signature(olmo_model.apply_fsdp2).parameters
            if not {"llm_mesh", "vit_mesh"} <= set(params):
                # Otherwise it reaches `fully_shard` as an unexpected kwarg, frames deeper
                raise OLMoConfigurationError(
                    f"fsdp.llm_sharding/vit_sharding are not supported by "
                    f"{type(olmo_model).__name__}")
            if cfg.fsdp.llm_sharding != cfg.fsdp.vit_sharding and cfg.max_grad_norm:
                # `clip_grad_norm` reduces every gradient in one `get_total_norm` call, which
                # cannot span two device meshes. Fail here rather than several hundred steps
                # into training with a mesh mismatch deep inside the norm.
                raise OLMoConfigurationError(
                    f"llm_sharding={cfg.fsdp.llm_sharding} and "
                    f"vit_sharding={cfg.fsdp.vit_sharding} put the two towers on different "
                    f"device meshes, which clip_grad_norm does not support. Use the same "
                    f"mode for both, or unset max_grad_norm.")
            log.info("Sharding: llm=%s vit=%s (connector follows vit)",
                     cfg.fsdp.llm_sharding, cfg.fsdp.vit_sharding)
        olmo_model.apply_fsdp2(**fsdp2_args)
        olmo_model.to_empty(device=device)
        if start_from is None:
            olmo_model.reset_with_pretrained_weights()
        elif cfg.reset_parameters:
            olmo_model.reset_parameters()
        fsdp_model = olmo_model
    else:
        raise NotImplementedError()

    torch.cuda.empty_cache()

    log.info(f"Total number of parameters: {olmo_model.num_params():,d}")
    log.info(f"Number of non-embedding parameters: {olmo_model.num_params(include_embedding=False):,d}")
    log.info(f"Peak GPU Memory (MB) after FSDP: {int(peak_gpu_memory() or 0)}")
    log.info("Model:")
    log.info(fsdp_model)

    # Construct optimizer/scheduler/checkpointer
    optim = cfg.optimizer.build_optimizer(fsdp_model)
    scheduler = cfg.scheduler
    checkpointer = cfg.checkpointer_config.build(cfg.save_overwrite)

    if not cfg.data.shuffle:
        raise ValueError("Using unshuffled data for training")

    # Construct data loader and evaluators
    train_loader = cfg.data.build_train_dataloader(
        model_config=cfg.model, 
        global_batch_size=cfg.global_train_batch_size, 
    )
    if cfg.eval_interval > 0 or cfg.eval_on_load:
        evaluators = [v.build_dataset_evaluator(
            model_config=cfg.model, 
            device=device) for v in cfg.evaluators]
    else:
        evaluators = None
    if cfg.inf_eval_interval > 0 or cfg.eval_on_load:
        inf_evaluators = [v.build_dataset_evaluator(
            model_config=cfg.model, 
            device=device) for v in cfg.inf_evaluators]
    else:
        inf_evaluators = None

    # Maybe build the BeakerLogger
    if "BEAKER_EXPERIMENT_ID" in os.environ and "BEAKER_TOKEN" in os.environ:
        if get_global_rank() == 0:
            beaker_logger = BeakerLogger.from_env(cfg.beaker_log_interval)
            beaker_logger.log_init()
        else:
            beaker_logger = None
    else:
        if cfg.beaker_log_interval > 0 and "BEAKER_EXPERIMENT_ID" in os.environ:
            logging.info(f"Beaker log interval set to {cfg.beaker_log_interval}, but beaker "
                         f"token is missing, so beaker logging will turned off")
        beaker_logger = None

    # Maybe start W&B run.
    if cfg.wandb is not None and (get_global_rank() == 0 or not cfg.wandb.rank_zero_only):
        if wandb is None:
            raise OLMoConfigurationError("wandb is not installed, install it or set --wandb=null")
        if cfg.save_folder:
            wandb_dir = Path(cfg.save_folder) / "wandb"
            wandb_dir.mkdir(parents=True, exist_ok=True)
            wandb_dir = str(wandb_dir)
        else:
            wandb_dir = None
        wandb_cfg = cfg.asdict(exclude=["wandb"])

        if "BEAKER_EXPERIMENT_ID" in os.environ:
            wandb_cfg["beaker_experiment_id"] = os.environ["BEAKER_EXPERIMENT_ID"]
            if beaker_logger is not None:
                wandb_cfg["beaker_url"] = beaker_logger.get_beaker_url()

        if is_resuming:
            wandb_cfg["resuming_from"] = start_from
        if is_resuming and (cfg.wandb.allow_resume or cfg.wandb.allow_fork):
            resume_run_id = saved_config.runtime_data.wandb_id
            resume_step = int(re.match(r".*step([0-9]+).*", lastest_checkpoint).group(1))
            from_step = f"{resume_run_id}?_step={resume_step}"
            if cfg.wandb.allow_fork:
                fork_from = from_step
                resume_from = None
            else:
                resume_from = from_step
                fork_from = None
            run_id = resume_run_id
        else:
            run_id = None
            fork_from = None
            resume_from = None

        wandb.init(
            dir=wandb_dir,
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            group=cfg.wandb.group,
            name=cfg.wandb.name,
            tags=cfg.wandb.tags,
            config=wandb_cfg,
            id=run_id,
            resume=resume_from,
            fork_from=fork_from,
            settings=wandb.Settings(init_timeout=180)
        )
        if hasattr(wandb.run, "get_url"):
            wandb_url = wandb.run.get_url()
        else:
            wandb_url = wandb.run.url
        if beaker_logger is not None:
            beaker_logger.add_wandb(wandb_url)  # add wandb url to beaker description

        if cfg.wandb.finish_on_sigterm:
            # Try to make sure wandb will always finish cleanly if we get preempted
            # This is a bit of hack, but its useful since we can't use wandb.resume if wandb
            # did not finish cleanly

            def _signal_handler(signum, frame):
                # The dataloader workers might die and send us SIGCHLD which can interrupt this
                # method, so we ignore SIGCHLD here to avoid this
                # We are exiting anyway so its probably fine?
                signal.signal(signal.SIGCHLD, signal.SIG_IGN)
                log.warning(f"Getting {signum}, finish wandb then exiting")
                if wandb.run:
                    try:
                        wandb.finish(1)
                    except Exception as e:
                        log.warning(f"Unable to finish wandb {e}")
                exit(1)
            signal.signal(signal.SIGTERM, _signal_handler)
    else:
        wandb_url = None

    # Fill in some runtime data so it will be recorded when we save the config
    cfg.runtime_data = RuntimeData(
        hostname=socket.gethostname(),
        date=datetime.now().strftime("%m/%d/%Y, %H:%M"),
        world_size=get_world_size(),
        beaker_experiment_id=os.environ.get("BEAKER_EXPERIMENT_ID"),
        beaker_experiment_url=(None if beaker_logger is None else
                               beaker_logger.get_beaker_url()),
        wandb_url=wandb_url,
        wandb_id=wandb.run.id if (wandb is not None and wandb.run) else None,
        args=" ".join(sys.argv),
        resuming_from=start_from if is_resuming else None,
    )

    # Save the config in a top-level file, note if we are resuming
    # the current config will still be saved next to new checkpoints
    if not cfg.dry_run and not is_resuming:
        if get_global_rank() == 0 and cfg.save_folder is not None:
            write_file(cfg.save_folder, "config.yaml",
                       OmegaConf.to_yaml(cfg, resolve=True), cfg.save_overwrite)
    barrier()

    with Trainer(
        cfg=cfg,
        loss_fn=cfg.default_loss_fn.build_loss_fn(cfg.response_logits_only),
        epoch=cfg.epoch,
        model=olmo_model,
        fsdp_model=fsdp_model,
        checkpointer=checkpointer,
        optim=optim,
        scheduler=scheduler,
        train_loader=train_loader,
        device=device,
        evaluators=evaluators,
        inference_evaluators=inf_evaluators,
        beaker_logger=beaker_logger,
    ) as trainer:

        if start_from:
            # Load the starting checkpoint if there is one
            t0 = time.perf_counter()
            if start_from_unsharded:
                log.info(f"Loading unsharded model from {start_from}")
                load_model_state_unsharded(start_from, fsdp_model)
            else:
                if reset_train and reset_opt:
                    log.info(f"Loading model from {start_from}")
                elif not reset_opt and not reset_train:
                    log.info(f"Resuming from checkpoint {start_from}")
                else:
                    log.info(f"Restoring checkpoint {start_from}, but resetting "
                             f"{'Trainer' if reset_train else 'Optimizer'}")
                trainer.restore_checkpoint(
                    start_from,
                    load_optimizer_state=not reset_opt,
                    load_trainer_state=not reset_train,
                    allow_missing_keys=cfg.reset_parameters,
                    allow_shape_mismatch=cfg.allow_shape_mismatch,
                )
            log.info(f"Checkpoint successfully loaded in {time.perf_counter()-t0:0.1f} seconds")
            barrier()

        for name, param in fsdp_model.named_parameters():
            if not torch.all(torch.isfinite(param)):
                raise ValueError(name)

        # Ready to start training
        if not cfg.dry_run:
            log.info("Starting training...")
            trainer.fit()
            log.info("Training complete")
        else:
            log.info("Dry run complete")


if __name__ == "__main__":
    prepare_torchrun_environment()

    try:
        yaml_path, args_list = sys.argv[1], sys.argv[2:]
    except IndexError:
        raise OLMoCliError(f"Usage: {sys.argv[0]} [CONFIG_PATH] [OPTIONS]")

    cfg = TrainConfig.load(yaml_path, [clean_opt(s) for s in args_list])
    run_trainer(cfg)
