import os
import pandas as pd
import wandb
import re
import numpy as np

def extract_data_from_csv(csv_path):
    try:
        df = pd.read_csv(csv_path)
        return df
    except Exception as e:
        print(f"Error reading CSV {csv_path}: {e}")
        # Try manual parsing for CSV files that might have unusual format
        rows = []
        with open(csv_path, 'r') as f:
            for line in f:
                rows.append(line.strip().split(','))
        return pd.DataFrame(rows[1:], columns=rows[0])

def extract_automorphism_data(file_path):
    """Extract automorphism levels and corresponding metrics from the file"""
    auto_levels = []
    metrics = []
    variances = []
    model_name = "unknown"
    
    with open(file_path, 'r') as f:
        for line in f:
            if '自同构水平:' in line:
                # Extract automorphism levels
                auto_str = line.split(':', 1)[1].strip()
                try:
                    auto_levels = eval(auto_str)  # Safe for list literals
                except:
                    print(f"Could not parse automorphism levels: {auto_str}")
            
            if '指标值:' in line:
                # Extract metric values
                metrics_str = line.split(':', 1)[1].strip()
                try:
                    metrics = eval(metrics_str)  # Safe for list literals
                except:
                    print(f"Could not parse metrics: {metrics_str}")
            
            if '方差值:' in line:
                # Extract variance values
                var_str = line.split(':', 1)[1].strip()
                try:
                    variances = eval(var_str)  # Safe for list literals
                except:
                    print(f"Could not parse variances: {var_str}")
            
            if 'raw_data:' in line:
                # Extract model name
                raw_data_str = line.split(':', 1)[1].strip()
                match = re.search(r"'([^']+)'", raw_data_str)
                if match:
                    model_name = match.group(1)
    
    return model_name, auto_levels, metrics, variances

def upload_to_wandb(model_name, auto_levels, metrics, variances, dataset_name="Cora", metric_name="Hits@1", project_name=None):
    """Upload the data to wandb"""
    if project_name is None:
        project_name = f"{dataset_name}_Automorphism_Analysis"
    
    # Initialize wandb
    run = wandb.init(project=project_name, name=f"{dataset_name}_{model_name}_analysis", reinit=True)
    
    # Set config
    wandb.config.update({
        "dataset": dataset_name,
        "model": model_name,
        "metric": metric_name
    })
    
    # Create a table
    columns = ["automorphism_level", "metric_value", "variance"]
    table = wandb.Table(columns=columns)
    
    # Log the data points
    for auto, metric, var in zip(auto_levels, metrics, variances):
        table.add_data(auto, metric, var)
        wandb.log({
            "automorphism_level": auto,
            f"{metric_name}": metric,
            f"{metric_name}_variance": var
        })
    
    # Log the table
    wandb.log({"results_table": table})
    
    # Create a custom plot
    data = [[x, y] for (x, y) in zip(auto_levels, metrics)]
    wandb.log({f"{metric_name}_vs_automorphism": wandb.plot.scatter(
        table_name="automorphism_analysis",
        x="automorphism_level", 
        y=f"{metric_name}",
        title=f"{model_name} performance vs automorphism level")})
    
    # Finish the run
    wandb.finish()

def main():
    # Specify the file path
    summary_file = "results/Cora_all_experiments_summary.txt"
    csv_file = "results/syn_Cora_BUDDYtuned.csv"
    
    if os.path.exists(csv_file):
        # Extract from CSV
        print(f"Processing CSV file: {csv_file}")
        df = extract_data_from_csv(csv_file)
        print(f"CSV columns: {df.columns}")
    
    # Extract data from summary file
    if os.path.exists(summary_file):
        print(f"Found summary file: {summary_file}")
        model_name, auto_levels, metrics, variances = extract_automorphism_data(summary_file)
        
        if auto_levels and metrics:
            print(f"Uploading data for model {model_name}")
            print(f"Automorphism levels: {auto_levels}")
            print(f"Performance metrics: {metrics}")
            upload_to_wandb(model_name, auto_levels, metrics, variances, dataset_name="Cora")
        else:
            print("Failed to extract data from the summary file")
    else:
        print(f"Summary file not found: {summary_file}")
        
    # You can also use the more comprehensive script for all CSV files
    print("\nTo upload all results, you can run:")
    print("python upload_results_to_wandb.py --project 'Your_Project_Name'")
    print("\nTo upload a specific file:")
    print("python upload_results_to_wandb.py --file results/syn_Cora_BUDDYtuned.csv --project 'Your_Project_Name'")

if __name__ == "__main__":
    main() 