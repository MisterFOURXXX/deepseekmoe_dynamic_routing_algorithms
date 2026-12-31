import numpy as np
import pandas as pd

from .routing_metrics import format_int_list


def print_finetuning_summary(trainer, resource_monitor, moemetrics_callback, train_result):
    """Print the original fine-tuning table, extended with hard-pruning fields."""
    rm = resource_monitor.resource_metrics or []
    avg_gpu_memory = np.mean([m['gpu_mem_gb'] for m in rm]) if rm else 0.0
    avg_system_memory = np.mean([m['sys_mem_gb'] for m in rm]) if rm else 0.0
    avg_gpu_usage = np.mean([m['gpu_util'] for m in rm]) if rm else 0.0
    avg_cpu_usage = np.mean([m['cpu_pct'] for m in rm]) if rm else 0.0
    avg_tps = np.mean([m['tokens_per_sec'] for m in rm]) if rm else 0.0

    max_vio_values = moemetrics_callback.max_vio_values
    avg_max_vio = np.mean(max_vio_values) if max_vio_values else 0.0
    min_max_vio = np.min(max_vio_values) if max_vio_values else 0.0
    max_max_vio = np.max(max_vio_values) if max_vio_values else 0.0

    batch_max_vio_values = moemetrics_callback.batch_max_vio_values
    avg_batch_max_vio = np.mean(batch_max_vio_values) if batch_max_vio_values else 0.0
    min_batch_max_vio = np.min(batch_max_vio_values) if batch_max_vio_values else 0.0
    max_batch_max_vio = np.max(batch_max_vio_values) if batch_max_vio_values else 0.0

    moe_hist = moemetrics_callback.metrics_history or []
    active_params_values = [m.get('active_params', 0) for m in moe_hist]
    avg_active_params = np.mean(active_params_values) if active_params_values else 0.0
    avg_k_values = [m.get('avg_k_l', 0.0) for m in moe_hist]
    avg_k = np.mean(avg_k_values) if avg_k_values else 0.0
    _final_k = (getattr(moemetrics_callback, "final_model_summary", None) or {}).get(
        "avg_k_per_layer"
    )
    if _final_k:
        avg_k = float(np.mean(_final_k))

    final_train_loss = getattr(train_result, 'training_loss', None)
    if (final_train_loss is None or final_train_loss == 0.0) and moe_hist:
        final_train_loss = moe_hist[-1].get('train_loss')
    if (final_train_loss is None or final_train_loss == 0.0) and getattr(trainer, "state", None) and trainer.state.log_history:
        for entry in reversed(trainer.state.log_history):
            if 'loss' in entry:
                final_train_loss = entry['loss']
                break

    final_summary = getattr(moemetrics_callback, "final_model_summary", None) or {}
    initial_report = getattr(moemetrics_callback, "initial_parameter_report", None) or {}
    last_hist = moe_hist[-1] if moe_hist else {}
    per_layer_e = final_summary.get("experts_per_layer") or last_hist.get("experts_per_layer") or []
    if not per_layer_e and moemetrics_callback.n_experts_per_layer:
        per_layer_e = list(moemetrics_callback.n_experts_per_layer)
    final_total = final_summary.get("total_params", last_hist.get("total_params"))
    final_active = final_summary.get("active_params", avg_active_params)

    results_table = {
        'Metric': [
            'Average TPS', 'Final Training Loss',
            'Average CPU Usage (%)', 'Average GPU Usage (Per Core / %)',
            'Average System Memory (GB)', 'Average GPU Memory (Per Core / GB)',
            'Average MaxVIO_global', 'Lowest MaxVIO_global', 'Highest MaxVIO_global',
            'Average MaxVIO_batch', 'Lowest MaxVIO_batch', 'Highest MaxVIO_batch',
            'Average Active Parameters',
            'Initial Baseline Parameters',
            'Initial DYNMoE Parameters (incl. thresholds)',
            'Final Compacted DYNMoE Parameters',
            'Final Active Parameters per Token',
            'Average Active k_l',
            'Per-Layer E_l',
        ],
        'Value': [
            f"{avg_tps:.0f}",
            f"{final_train_loss:.4f}" if final_train_loss is not None else 'N/A',
            f"{avg_cpu_usage:.1f}",
            f"{avg_gpu_usage:.1f}",
            f"{avg_system_memory:.2f}",
            f"{avg_gpu_memory:.2f}",
            f"{avg_max_vio:.4f}",
            f"{min_max_vio:.4f}",
            f"{max_max_vio:.4f}",
            f"{avg_batch_max_vio:.4f}",
            f"{min_batch_max_vio:.4f}",
            f"{max_batch_max_vio:.4f}",
            f"{avg_active_params:,.0f}",
            f"{int(initial_report.get('initial_baseline_params')):,}" if initial_report.get('initial_baseline_params') is not None else 'N/A',
            f"{int(initial_report.get('initial_dynmoe_params')):,}" if initial_report.get('initial_dynmoe_params') is not None else 'N/A',
            f"{int(final_total):,}" if final_total is not None else 'N/A',
            f"{int(final_active):,}" if final_active is not None else 'N/A',
            f"{avg_k:.2f}",
            format_int_list(per_layer_e) if per_layer_e else 'N/A',
        ],
    }

    df = pd.DataFrame(results_table)
    print("\n" + "=" * 60)
    print("Fine-tuning Results Summary")
    print("=" * 60)
    print(df.to_string(index=False))
    print("=" * 60)
