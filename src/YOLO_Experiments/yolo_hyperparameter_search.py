#!/usr/bin/env python3
"""
YOLOv8 Hyperparameter Grid Search for Caddisfly Detection
Author: [Your Name]
Date: 2024
Description: Systematic hyperparameter optimization for YOLO models
"""

import os
import yaml
import json
import pandas as pd
import itertools
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import torch
from typing import Dict, List, Any

# Define hyperparameter search space
PARAM_GRID = {
    'model': ['yolov8n.pt', 'yolov8s.pt'],
    'lr0': [0.005, 0.01],
    'momentum': [0.937, 0.95],
    'optimizer': ['SGD', 'AdamW'],
    'imgsz': [320, 480],
    'epochs': [100, 150],
    'mosaic': [0.5, 1.0],
    'degrees': [10.0, 20.0],
}

# Fixed parameters
FIXED_PARAMS = {
    'batch': 8,
    'weight_decay': 0.0005,
    'mixup': 0.0,              # Disabled for fine details
    'flipud': 0.5,
    'fliplr': 0.5,
    'scale': 0.5,
    'translate': 0.1,
    'hsv_h': 0.015,
    'hsv_s': 0.7,
    'hsv_v': 0.4,
    'perspective': 0.0,
    'crop_fraction': 1.0,
    'close_mosaic': 10,
    'amp': True,
    'seed': 42,
    'patience': 50,
    'cache': True,
    'workers': 8,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

class YOLOGridSearch:
    def __init__(self, data_yaml: str, output_dir: str = './grid_search_results'):
        self.data_yaml = data_yaml
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_file = self.output_dir / f'grid_search_results_{self.timestamp}.csv'
        self.checkpoint_file = self.output_dir / f'checkpoint_{self.timestamp}.json'
        
    def generate_experiment_id(self, params: Dict[str, Any]) -> str:
        """Generate unique experiment ID based on parameters"""
        model_abbr = 'n' if 'yolov8n' in params['model'] else 's'
        opt_abbr = 'S' if params['optimizer'] == 'SGD' else 'A'
        exp_id = f"{model_abbr}{int(params['lr0']*1000)}_{opt_abbr}{int(params['momentum']*1000)}_i{params['imgsz']}_e{params['epochs']}"
        return exp_id
    
    def load_checkpoint(self) -> List[str]:
        """Load completed experiments from checkpoint"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
                return checkpoint.get('completed', [])
        return []
    
    def save_checkpoint(self, completed: List[str]):
        """Save checkpoint with completed experiments"""
        checkpoint = {
            'completed': completed,
            'timestamp': self.timestamp,
            'last_updated': datetime.now().isoformat()
        }
        with open(self.checkpoint_file, 'w') as f:
            json.dump(checkpoint, f, indent=2)
    
    def train_single_experiment(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Train a single experiment with given parameters"""
        exp_id = self.generate_experiment_id(params)
        print(f"\n{'='*60}")
        print(f"🚀 Starting Experiment: {exp_id}")
        print(f"{'='*60}")
        
        # Merge parameters
        train_params = {**FIXED_PARAMS, **params}
        train_params['data'] = self.data_yaml
        train_params['project'] = str(self.output_dir / 'runs')
        train_params['name'] = exp_id
        train_params['exist_ok'] = False
        train_params['save'] = True
        train_params['val'] = True
        
        # Print configuration
        print("Configuration:")
        for key, value in params.items():
            print(f"  {key}: {value}")
        
        try:
            # Initialize and train model
            model = YOLO(params['model'])
            results = model.train(**train_params)
            
            # Validate and get metrics
            metrics = model.val()
            
            # Prepare results
            experiment_results = {
                'exp_id': exp_id,
                'timestamp': datetime.now().isoformat(),
                **params,
                'mAP50': float(metrics.box.map50),
                'mAP50-95': float(metrics.box.map),
                'precision': float(metrics.box.mp),
                'recall': float(metrics.box.mr),
                'train_time': results.t,  # Training time
                'status': 'completed',
                'best_model_path': str(Path(train_params['project']) / exp_id / 'weights' / 'best.pt')
            }
            
            print(f"✅ Experiment {exp_id} completed successfully!")
            print(f"📊 mAP50: {experiment_results['mAP50']:.4f}")
            print(f"📊 mAP50-95: {experiment_results['mAP50-95']:.4f}")
            
        except Exception as e:
            print(f"❌ Experiment {exp_id} failed: {str(e)}")
            experiment_results = {
                'exp_id': exp_id,
                'timestamp': datetime.now().isoformat(),
                **params,
                'status': 'failed',
                'error': str(e)
            }
        
        return experiment_results
    
    def run_grid_search(self):
        """Run complete grid search"""
        print(f"🔍 Starting Grid Search - {self.timestamp}")
        print(f"📁 Output directory: {self.output_dir}")
        
        # Generate all parameter combinations
        param_names = list(PARAM_GRID.keys())
        param_values = list(PARAM_GRID.values())
        all_combinations = list(itertools.product(*param_values))
        
        total_experiments = len(all_combinations)
        print(f"📊 Total experiments: {total_experiments}")
        
        # Load checkpoint
        completed = self.load_checkpoint()
        print(f"✅ Previously completed: {len(completed)}")
        
        # Results storage
        all_results = []
        
        # Run experiments
        for i, combination in enumerate(all_combinations):
            # Create parameter dictionary
            params = dict(zip(param_names, combination))
            exp_id = self.generate_experiment_id(params)
            
            # Skip if already completed
            if exp_id in completed:
                print(f"\n⏭️  Skipping {exp_id} (already completed)")
                continue
            
            print(f"\n🔄 Progress: {i+1}/{total_experiments}")
            
            # Run experiment
            results = self.train_single_experiment(params)
            all_results.append(results)
            
            # Update checkpoint
            if results['status'] == 'completed':
                completed.append(exp_id)
                self.save_checkpoint(completed)
            
            # Save intermediate results
            df = pd.DataFrame(all_results)
            df.to_csv(self.results_file, index=False)
            print(f"💾 Results saved to: {self.results_file}")
        
        # Final summary
        print(f"\n{'='*60}")
        print(f"✅ Grid Search Completed!")
        print(f"{'='*60}")
        
        # Load all results (including previous runs)
        if self.results_file.exists():
            df = pd.read_csv(self.results_file)
            completed_df = df[df['status'] == 'completed']
            
            if not completed_df.empty:
                # Find best model
                best_idx = completed_df['mAP50'].idxmax()
                best_experiment = completed_df.loc[best_idx]
                
                print(f"\n🏆 Best Experiment: {best_experiment['exp_id']}")
                print(f"   mAP50: {best_experiment['mAP50']:.4f}")
                print(f"   mAP50-95: {best_experiment['mAP50-95']:.4f}")
                print(f"   Configuration:")
                for param in PARAM_GRID.keys():
                    print(f"     {param}: {best_experiment[param]}")
                print(f"   Model path: {best_experiment['best_model_path']}")
                
                # Save best configuration
                best_config = {param: best_experiment[param] for param in PARAM_GRID.keys()}
                best_config['exp_id'] = best_experiment['exp_id']
                best_config['metrics'] = {
                    'mAP50': float(best_experiment['mAP50']),
                    'mAP50-95': float(best_experiment['mAP50-95']),
                    'precision': float(best_experiment['precision']),
                    'recall': float(best_experiment['recall'])
                }
                
                best_config_path = self.output_dir / f'best_config_{self.timestamp}.yaml'
                with open(best_config_path, 'w') as f:
                    yaml.dump(best_config, f, default_flow_style=False)
                print(f"\n💾 Best configuration saved to: {best_config_path}")
        
        return all_results

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='YOLOv8 Hyperparameter Grid Search')
    parser.add_argument('--data', type=str, required=True, help='Path to dataset YAML')
    parser.add_argument('--output_dir', type=str, default='./grid_search_results', 
                       help='Output directory for results')
    parser.add_argument('--config', type=str, help='Custom parameter grid configuration file')
    
    args = parser.parse_args()
    
    # Load custom parameter grid if provided
    if args.config:
        with open(args.config, 'r') as f:
            custom_grid = yaml.safe_load(f)
            PARAM_GRID.update(custom_grid.get('param_grid', {}))
            FIXED_PARAMS.update(custom_grid.get('fixed_params', {}))
    
    # Run grid search
    searcher = YOLOGridSearch(args.data, args.output_dir)
    searcher.run_grid_search()

if __name__ == '__main__':
    main()
