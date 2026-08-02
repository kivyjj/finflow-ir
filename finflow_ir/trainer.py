import torch
import numpy as np
import wandb
from config import config


class Trainer:
    def __init__(self, system, train_loader, val_loader, optimizer, scheduler):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.system = system
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config

        # 实例化探测评估器
        from finflow_ir.evaluator import Evaluator
        self.evaluator = Evaluator(system, device)

    def train_epoch(self, epoch):
        self.system.train()
        self.system.current_epoch = epoch
        total_loss_meter = 0.0

        from tqdm import tqdm
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.config.epochs}")
        for batch_dict in pbar:
            self.optimizer.zero_grad()

            loss, metrics_dict, _ = self.system(batch_dict, mode='train')
            loss.backward()

            # 梯度裁剪防爆
            torch.nn.utils.clip_grad_norm_(self.system.parameters(), max_norm=1.0)

            self.optimizer.step()
            total_loss_meter += loss.item()

            pbar.set_postfix({
                'Total': f"{loss.item():.3f}",
                'Flow': f"{metrics_dict['flow']:.3f}",
                'Risk': f"{metrics_dict['risk']:.3f}"
            })

            if wandb.run is not None:
                wandb.log({f"Train_Loss/{k}": v for k, v in metrics_dict.items()})

        if self.scheduler is not None:
            self.scheduler.step()

        return total_loss_meter / len(self.train_loader)

    def fit(self):
        # 🚨 终极瘦身：直接监控最高决策 AUROC 即可
        best_auroc = 0.0

        for epoch in range(1, self.config.epochs + 1):
            # 1. 训练一个 Epoch
            train_loss = self.train_epoch(epoch)
            print(f"Epoch {epoch} | Avg Train Loss: {train_loss:.4f}")

            # 2. 每个 Epoch 均运行全维度的探测评估 (Probing Evaluation)
            # 🚨 默认传入 is_pretraining=False，执行最饱满的四维一体指标计算
            val_metrics = self.evaluator.evaluate(self.val_loader)

            # 3. 完美的单步 Wandb 同步
            if wandb.run is not None:
                # 拼装训练状态
                wandb_log_dict = {
                    "Epoch": epoch,
                    "Train/Avg_Loss": train_loss,
                    "Train/Learning_Rate": self.optimizer.param_groups[0]['lr']
                }

                # 动态打包所有 Evaluator 返回的指标
                for metric_key, metric_val in val_metrics.items():
                    wandb_log_dict[f"Val/{metric_key}"] = metric_val

                # 一键同步给 Wandb
                wandb.log(wandb_log_dict)

            # =======================================================
            # 4. 🚨 核心保存策略：直接按分类最高 AUROC 保存模型
            # =======================================================
            current_metric = val_metrics['val_auroc']
            if current_metric > best_auroc:
                best_auroc = current_metric
                torch.save(self.system.state_dict(), f"{self.config.save_dir}/twinfin_best.pt")
                print(f"🌟 New Best Model Saved! [AUROC: {current_metric:.4f}]")

        print("\n" + "=" * 50)
        print(f"🎉 一阶段大一统训练彻底结束! 最优分类器 AUROC -> {best_auroc:.4f}")
        print("=" * 50)
