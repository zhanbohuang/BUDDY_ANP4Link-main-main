import os
import pandas as pd
import wandb
import re
import numpy as np

def upload_buddy_csv(csv_path, project_name="Cora_GNN_Analysis"):
    """Upload the BUDDY CSV results to wandb"""
    print(f"Processing file: {csv_path}")
    
    try:
        # Read CSV file
        df = pd.read_csv(csv_path)
        metric_columns = df.columns[1:]  # Skip the first column (name tag)
        
        # Process each row (experiment)
        for index, row in df.iterrows():
            name_tag = row['Metric']
            print(f"Processing experiment: {name_tag}")
            
            # Extract metadata from the name tag
            info = {}
            if "Cora" in name_tag:
                info['dataset'] = "Cora"
            elif "Citeseer" in name_tag:
                info['dataset'] = "Citeseer"
            
            # Extract model name
            if "BUDDY" in name_tag:
                info['model'] = "BUDDY"
            elif "gcn" in name_tag.lower():
                info['model'] = "GCN"
            
            # Extract edge information
            inter_match = re.search(r'inter([\d\.]+)', name_tag)
            if inter_match:
                info['inter_ratio'] = float(inter_match.group(1))
            
            intra_match = re.search(r'intra([\d\.]+)', name_tag)
            if intra_match:
                info['intra_ratio'] = float(intra_match.group(1))
            
            total_match = re.search(r'total(\d+)', name_tag)
            if total_match:
                info['total_edges'] = int(total_match.group(1))
            
            # Extract automorphism score if available
            arscore_match = re.search(r'ArScore_([\d\.]+)', name_tag)
            if arscore_match:
                info['automorphism_score'] = float(arscore_match.group(1))
            
            # Initialize wandb run with a meaningful name
            run_name = f"{info.get('dataset', 'unknown')}_{info.get('model', 'unknown')}"
            if 'total_edges' in info:
                run_name += f"_edges{info['total_edges']}"
            if 'automorphism_score' in info:
                run_name += f"_auto{info['automorphism_score']:.2f}"
            
            run = wandb.init(project=project_name, name=run_name, config=info, reinit=True)
            
            # Upload metrics
            metrics = {}
            for col in metric_columns:
                value = row[col]
                if isinstance(value, str) and "±" in value:
                    # Extract mean and std from format like "24.32 ± 6.26"
                    parts = value.split("±")
                    if len(parts) == 2:
                        mean = float(parts[0].strip())
                        std = float(parts[1].strip())
                        metrics[col] = mean
                        metrics[f"{col}_std"] = std
                elif pd.notna(value):
                    # Handle numeric values
                    try:
                        metrics[col] = float(value)
                    except (ValueError, TypeError):
                        metrics[col] = value
            
            # Log all metrics to wandb
            wandb.log(metrics)
            
            # Create a custom summary table
            table_data = [[col, metrics.get(col, "N/A"), metrics.get(f"{col}_std", "N/A")] 
                        for col in metric_columns if col in metrics]
            
            if table_data:
                table = wandb.Table(columns=["Metric", "Value", "Std"], data=table_data)
                wandb.log({"metrics_summary": table})
            
            # Finish the run
            wandb.finish()
            print(f"Successfully uploaded metrics for {name_tag}")
        
        return True
    
    except Exception as e:
        print(f"Error processing file {csv_path}: {e}")
        import traceback
        traceback.print_exc()
        return False

def upload_summary_txt(txt_path, project_name="Cora_GNN_Analysis"):
    """Upload summary text file results to wandb"""
    print(f"Processing summary file: {txt_path}")
    
    try:
        with open(txt_path, 'r') as f:
            content = f.read()
        
        # Extract model and dataset information from the header
        header_match = re.search(r'=+ (.*?) 实验结果汇总 =+\s+模型: (.*?), 评估指标: (.*?),', content, re.DOTALL)
        if header_match:
            dataset = header_match.group(1).strip()
            model = header_match.group(2).strip()
            main_metric = header_match.group(3).strip()
            print(f"Found dataset: {dataset}, model: {model}, main metric: {main_metric}")
        else:
            dataset = "Unknown"
            model = "Unknown"
            main_metric = "Unknown"
        
        # Extract experiment sections
        # Pattern: 实验配置: xxxx\n自同构分数: xxxx\n  metric1: value1\n  metric2: value2\n...
        experiment_sections = re.findall(r'实验配置: (.*?)\n自同构分数: ([\d\.]+)\n(.*?)(?=-{10,}|\Z)', content, re.DOTALL)
        
        for exp_config, auto_score, metrics_text in experiment_sections:
            print(f"Processing experiment: {exp_config}")
            
            # Extract experiment configuration
            config = {
                'dataset': dataset,
                'model': model,
                'main_metric': main_metric,
                'automorphism_score': float(auto_score)
            }
            
            # Parse inter/intra/edges from experiment config
            if "inter" in exp_config:
                inter_match = re.search(r'inter([\d\.]+)', exp_config)
                if inter_match:
                    config['inter_ratio'] = float(inter_match.group(1))
            
            if "intra" in exp_config:
                intra_match = re.search(r'intra([\d\.]+)', exp_config)
                if intra_match:
                    config['intra_ratio'] = float(intra_match.group(1))
            
            if "edges" in exp_config:
                edges_match = re.search(r'edges(\d+)', exp_config)
                if edges_match:
                    config['total_edges'] = int(edges_match.group(1))
            
            # Parse metrics
            metrics = {}
            for line in metrics_text.strip().split('\n'):
                if ':' in line:
                    parts = line.strip().split(':', 1)
                    metric_name = parts[0].strip()
                    if len(parts) > 1:
                        metric_value = parts[1].strip()
                        
                        # Try to extract mean and std from format like "36.00 ± 2.96"
                        mean_std_match = re.search(r'([\d\.]+)\s*±\s*([\d\.]+)', metric_value)
                        if mean_std_match:
                            metrics[metric_name] = float(mean_std_match.group(1))
                            metrics[f"{metric_name}_std"] = float(mean_std_match.group(2))
                        else:
                            try:
                                metrics[metric_name] = float(metric_value)
                            except ValueError:
                                metrics[metric_name] = metric_value
            
            # Initialize wandb run
            run_name = f"{dataset}_{model}"
            if 'total_edges' in config:
                run_name += f"_edges{config['total_edges']}"
            if 'automorphism_score' in config:
                run_name += f"_auto{config['automorphism_score']:.2f}"
            
            run = wandb.init(project=project_name, name=run_name, config=config, reinit=True)
            
            # Log all metrics to wandb
            wandb.log(metrics)
            
            # Create a custom summary table
            table_data = [[metric, value, metrics.get(f"{metric}_std", "N/A")] 
                        for metric, value in metrics.items() if not metric.endswith('_std')]
            
            if table_data:
                table = wandb.Table(columns=["Metric", "Value", "Std"], data=table_data)
                wandb.log({"metrics_summary": table})
            
            # Finish the run
            wandb.finish()
            print(f"Successfully uploaded metrics for {exp_config}")
        
        return True
    
    except Exception as e:
        print(f"Error processing file {txt_path}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    # Set the project name
    project_name = "Cora_GNN_Analysis"
    
    # Upload BUDDY CSV results
    buddy_csv = "results/syn_Cora_BUDDYtuned.csv"
    if os.path.exists(buddy_csv):
        print(f"\nUploading BUDDY results from {buddy_csv}")
        upload_buddy_csv(buddy_csv, project_name)
    else:
        print(f"File not found: {buddy_csv}")
    
    # Upload GCN CSV results
    gcn_csv = "results/syn_Cora_GCNtuned.csv"
    if os.path.exists(gcn_csv):
        print(f"\nUploading GCN results from {gcn_csv}")
        upload_buddy_csv(gcn_csv, project_name)
    else:
        print(f"File not found: {gcn_csv}")
    
    # Upload summary results
    summary_file = "results/Cora_all_experiments_summary.txt"
    if os.path.exists(summary_file):
        print(f"\nUploading summary results from {summary_file}")
        upload_summary_txt(summary_file, project_name)
    else:
        print(f"File not found: {summary_file}")
    
    print("\nAll uploads complete!")

if __name__ == "__main__":
    main() 