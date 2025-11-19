import os
import platform
import torch
from torch.utils.data import DataLoader
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.plugins import DDPPlugin  # PL 1.7 用这个

from src.model_LN_prompt import Model
from src.dataset_retrieval import Sketchy
from experiments.options import opts


def _safe_workers(n: int) -> int:
    # Windows 上多进程 DataLoader 容易因 pickling / spawn 报错，先置 0
    if platform.system() == "Windows":
        return 0
    return max(int(n), 0)


if __name__ == '__main__':
    # --------- Data & Dataloaders ---------
    dataset_transforms = Sketchy.data_transform(opts)#image to tensor

    train_dataset = Sketchy(opts, dataset_transforms, mode='train', return_orig=False)
    val_dataset = Sketchy(opts, dataset_transforms, mode='val',
                          used_cat=train_dataset.all_categories, return_orig=False)

    num_workers = _safe_workers(getattr(opts, "workers", 0))

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=opts.batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=True,
        drop_last=False
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=opts.batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=False,
        drop_last=False
    )

    # --------- Logger ---------
    logger = TensorBoardLogger('tb_logs', name=opts.exp_name)

    # --------- Checkpointing ---------
    ckpt_dir = os.path.join('saved_models', opts.exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)


    ''''''
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',
        dirpath=ckpt_dir,
        filename="{epoch:02d}-{top10:.2f}",
        mode='min',
        save_last=True
    )

    ckpt_path = os.path.join(ckpt_dir, 'last.ckpt')
    if not os.path.exists(ckpt_path):
        ckpt_path = None
    else:
        print(f"resuming training from {ckpt_path}")

    # --------- Dist config (Windows: gloo; 单卡则不开分布式) ---------
    # 避免使用主机名，直接绑定到本机
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")

    num_gpus = torch.cuda.device_count()
    print(f"[INFO] Detected GPUs: {num_gpus}")

    if num_gpus <= 1:
        # 单卡：完全关闭分布式
        trainer = Trainer(
            accelerator="gpu" if num_gpus == 1 else None,
            gpus=1 if num_gpus == 1 else 0,
            min_epochs=1,
            max_epochs=2000,
            benchmark=True,
            logger=logger,
            check_val_every_n_epoch=1,
            callbacks=[checkpoint_callback],
            log_every_n_steps=50,
            strategy=None
        )
    else:
        # 多卡：Windows/PL1.7 使用 DDP + gloo
        trainer = Trainer(
            accelerator="gpu",
            gpus=num_gpus,
            strategy=DDPPlugin(
                process_group_backend="gloo",
                find_unused_parameters=False,
                num_nodes=1
            ),
            replace_sampler_ddp=False,   # 保留你自己的 sampler
            min_epochs=1,
            max_epochs=2000,
            benchmark=True,
            logger=logger,
            check_val_every_n_epoch=5,
            callbacks=[checkpoint_callback],
            log_every_n_steps=50
        )

    # --------- Model ---------
    model = Model()#  提示工程，损失函数

    print("beginning training...good luck...")

    # PL 1.7 推荐用 fit(..., ckpt_path=...)
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=ckpt_path)
