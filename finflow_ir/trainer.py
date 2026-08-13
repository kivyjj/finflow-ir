import torch
import numpy as np
import wandb
from config import config


class Trainer:
    def __init__(self, system, train_loader, val_loader, test_loader=None, optimizer=None, scheduler=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.system = system
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader if test_loader is not None else val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config

        from finflow_ir.evaluator import Evaluator
        self.evaluator = Evaluator(system, device)

    def train_epoch(self, epoch):
        self.system.train()
        self.system.current_epoch = epoch
        total_loss_meter = 0.0

        from tqdm import tqdm
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.config.epochs} [Train]")
        for batch_dict in pbar:
            self.optimizer.zero_grad()

            loss, metrics_dict, _ = self.system(batch_dict, mode='train')
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.system.parameters(), max_norm=1.0)

            self.optimizer.step()
            total_loss_meter += loss.item()

            pbar.set_postfix({
                'Total': f"{loss.item():.3f}",
                'Flow': f"{metrics_dict['flow']:.3f}",
                'Recon': f"{metrics_dict['recon']:.3f}",
                'Risk': f"{metrics_dict['risk']:.3f}"
            })

            if wandb.run is not None:
                wandb.log({f"Train_Loss/{k}": v for k, v in metrics_dict.items()})

        if self.scheduler is not None:
            self.scheduler.step()

        return total_loss_meter / len(self.train_loader)

    @torch.no_grad()
    def validate_epoch(self, epoch):
        """🚀 极速验证：仅跑前向传播计算轻量级 Val Loss，耗时极短"""
        self.system.eval()
        total_val_loss = 0.0
        for batch_dict in self.val_loader:
            loss, _, _ = self.system(batch_dict, mode='train')
            total_val_loss += loss.item()
        return total_val_loss / len(self.val_loader)

    def fit(self):
        best_val_loss = float('inf')
        best_epoch = 1

        print("\n>> 🔥 HyFi-Flow-IR 训练正式点火！")
        for epoch in range(1, self.config.epochs + 1):
            # 1. 训练与轻量验证
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate_epoch(epoch)
            print(f"Epoch {epoch}/{self.config.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            # 2. Wandb 实时同步 Loss 曲线
            if wandb.run is not None:
                wandb.log({
                    "Epoch": epoch,
                    "Train/Avg_Loss": train_loss,
                    "Val/Avg_Loss": val_loss,
                    "Train/Learning_Rate": self.optimizer.param_groups[0]['lr']
                })

            # 🚀 3. 根据最小 Val Joint Loss 挑选并保存最优 Checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(self.system.state_dict(), f"{self.config.save_dir}/hyfi_flow_best.pt")
                print(f"🌟 [Best Checkpoint Saved] Epoch {epoch} | Min Val Loss: {val_loss:.4f}")

        print("\n" + "=" * 60)
        print(f"🎉 训练阶段完美结束! 最优 Checkpoint 出现在 Epoch {best_epoch} (Min Val Loss: {best_val_loss:.4f})")
        print("=" * 60)

        # ---------------------------------------------------------
        # 👑 4. 训练彻底结束后，仅对最优 Checkpoint 执行一次全维度终极大考
        # ---------------------------------------------------------
        print("\n=== 👑 正在加载最优 Checkpoint 执行全维度盲测终极评估 ===")
        self.system.load_state_dict(torch.load(f"{self.config.save_dir}/hyfi_flow_best.pt"))

        # 在测试集（或验证集）上执行一次最饱满的四大支柱指标结算
        final_test_metrics = self.evaluator.evaluate(self.test_loader)

        if wandb.run is not None:
            for metric_key, metric_val in final_test_metrics.items():
                wandb.log({f"Final_Test/{metric_key}": metric_val})

        return final_test_metrics
