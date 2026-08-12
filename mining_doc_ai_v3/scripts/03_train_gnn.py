#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch_geometric.loader import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from mining_ai.config import load_config
from mining_ai.gnn_model import GNNModelConfig, LayoutCandidateGNN, save_checkpoint
from mining_ai.utils import seed_everything


def load_graphs(paths: list[str]) -> list:
    return [torch.load(path, map_location="cpu", weights_only=False) for path in paths]


def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    cand_true, cand_pred = [], []
    err_true, err_prob = [], []
    role_true, role_pred = [], []
    losses = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            mask = batch.supervision_mask
            if mask.any():
                candidate_loss = F.cross_entropy(out["candidate_logits"], batch.candidate_target, ignore_index=-100)
                error_loss = F.binary_cross_entropy_with_logits(out["error_logits"][mask], batch.error_target[mask])
                role_loss = F.cross_entropy(out["role_logits"], batch.role_target, ignore_index=-100)
                losses.append(float((candidate_loss + error_loss + 0.25 * role_loss).item()))

                c_valid = batch.candidate_target != -100
                cand_true.extend(batch.candidate_target[c_valid].cpu().tolist())
                cand_pred.extend(out["candidate_logits"][c_valid].argmax(-1).cpu().tolist())
                err_true.extend(batch.error_target[mask].int().cpu().tolist())
                err_prob.extend(torch.sigmoid(out["error_logits"][mask]).cpu().tolist())
                r_valid = batch.role_target != -100
                role_true.extend(batch.role_target[r_valid].cpu().tolist())
                role_pred.extend(out["role_logits"][r_valid].argmax(-1).cpu().tolist())
    err_pred = [int(p >= 0.5) for p in err_prob]
    return {
        "loss": float(np.mean(losses)) if losses else math.nan,
        "candidate_accuracy": accuracy_score(cand_true, cand_pred) if cand_true else math.nan,
        "error_f1": f1_score(err_true, err_pred, zero_division=0) if err_true else math.nan,
        "error_precision": precision_score(err_true, err_pred, zero_division=0) if err_true else math.nan,
        "error_recall": recall_score(err_true, err_pred, zero_division=0) if err_true else math.nan,
        "role_accuracy": accuracy_score(role_true, role_pred) if role_true else math.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="레이아웃 후보 선택 GNN을 학습합니다.")
    parser.add_argument("manifest", help="workspace/graphs/dataset_manifest.json")
    parser.add_argument("--config", default=str(PROJECT / "config/default.yaml"))
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()

    cfg = load_config(args.config, args.project_root)
    train_cfg = cfg.section("training")
    seed = int(train_cfg.get("seed", 42))
    seed_everything(seed)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    train_graphs = load_graphs(manifest["splits"]["train"])
    valid_graphs = load_graphs(manifest["splits"]["valid"] or manifest["splits"]["test"])
    test_graphs = load_graphs(manifest["splits"]["test"] or manifest["splits"]["valid"])
    if not train_graphs or not valid_graphs:
        raise SystemExit("학습/검증 그래프가 부족합니다.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    gnn_cfg = cfg.section("gnn")
    model_cfg = GNNModelConfig(
        node_dim=int(manifest["node_dim"]),
        candidate_dim=int(manifest["candidate_dim"]),
        edge_dim=int(manifest["edge_dim"]),
        num_roles=len(manifest["roles"]),
        hidden_dim=int(gnn_cfg.get("hidden_dim", 256)),
        num_layers=int(gnn_cfg.get("num_layers", 3)),
        num_heads=int(gnn_cfg.get("num_heads", 4)),
        dropout=float(gnn_cfg.get("dropout", 0.2)),
    )
    model = LayoutCandidateGNN(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    all_errors = torch.cat([g.error_target[g.supervision_mask] for g in train_graphs])
    positives = float(all_errors.sum().item())
    negatives = float(all_errors.numel() - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], device=device)
    weights = gnn_cfg.get("loss_weights", {})
    w_c = float(weights.get("candidate", 1.0))
    w_e = float(weights.get("error", 0.6))
    w_r = float(weights.get("role", 0.25))

    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_graphs, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)

    best_score = -float("inf")
    bad_epochs = 0
    history: list[dict[str, float]] = []
    output = cfg.paths.gnn_checkpoint
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        batch_losses = []
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            mask = batch.supervision_mask
            if not mask.any():
                continue
            candidate_loss = F.cross_entropy(out["candidate_logits"], batch.candidate_target, ignore_index=-100)
            error_loss = F.binary_cross_entropy_with_logits(
                out["error_logits"][mask],
                batch.error_target[mask],
                pos_weight=pos_weight,
            )
            role_loss = F.cross_entropy(out["role_logits"], batch.role_target, ignore_index=-100)
            loss = w_c * candidate_loss + w_e * error_loss + w_r * role_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        metrics = evaluate(model, valid_loader, device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = float(np.mean(batch_losses)) if batch_losses else math.nan
        history.append(metrics)
        score = float(metrics["candidate_accuracy"]) + 0.35 * float(metrics["error_f1"])
        print(
            f"epoch={epoch:03d} train={metrics['train_loss']:.4f} val={metrics['loss']:.4f} "
            f"cand_acc={metrics['candidate_accuracy']:.4f} err_f1={metrics['error_f1']:.4f} role={metrics['role_accuracy']:.4f}"
        )
        if score > best_score + 1e-4:
            best_score = score
            bad_epochs = 0
            save_checkpoint(
                str(output),
                model,
                optimizer,
                epoch,
                metrics,
                metadata={
                    "dataset_manifest": str(Path(args.manifest).resolve()),
                    "roles": manifest["roles"],
                    "text_encoder": manifest["text_encoder"],
                    "max_candidates": manifest["max_candidates"],
                    "llm_candidate_name": str(gnn_cfg.get("llm_candidate_name", "__LLM__")),
                    "split_by": manifest["split_by"],
                },
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stopping")
                break

    history_path = output.with_suffix(".history.csv")
    with history_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(output, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = evaluate(model, test_loader, device)
    report_path = output.with_suffix(".test_metrics.json")
    report_path.write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ncheckpoint: {output}")
    print(f"test: {json.dumps(test_metrics, ensure_ascii=False)}")
    print("주의: 같은 월/동일 서식 페이지 분할 점수는 낙관적일 수 있습니다. 특허용 비교는 독립 날짜/작성자 문서로 수행하십시오.")


if __name__ == "__main__":
    main()
