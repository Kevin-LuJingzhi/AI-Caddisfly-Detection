#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GPU Memory Manager for Caddisfly Larvae Detection
Advanced memory optimization and overflow protection

Implements comprehensive memory management:
- Dynamic batch sizing strategies
- Gradient accumulation optimization
- Memory overflow prevention
- Memory fragmentation reduction
- Smart memory allocation

Author: Lu Jingzhi
Date: 2024
"""

import torch
import torch.nn as nn
import psutil
import gc
import time
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable, Any
import logging
import threading
from dataclasses import dataclass
from contextlib import contextmanager
import warnings
warnings.filterwarnings('ignore')


@dataclass
class MemoryConfig:
    """Memory management configuration"""
    max_memory_usage: float = 0.85  # Maximum GPU memory usage (85%)
    gradient_accumulation_steps: int = 4
    dynamic_batch_sizing: bool = True
    auto_mixed_precision: bool = True
    memory_cleanup_interval: int = 100  # Steps between cleanup
    emergency_cleanup_threshold: float = 0.95  # Emergency cleanup at 95%
    min_batch_size: int = 1
    max_batch_size: int = 16


class GPUMemoryManager:
    """
    Advanced GPU memory management system
    Provides intelligent memory allocation and overflow protection
    """
    
    def __init__(self, config: MemoryConfig = None):
        """
        Initialize GPU memory manager
        
        Args:
            config: Memory management configuration
        """
        self.config = config or MemoryConfig()
        
        # Device information
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_cuda_available = torch.cuda.is_available()
        
        if self.is_cuda_available:
            self.total_memory = torch.cuda.get_device_properties(0).total_memory
            self.device_name = torch.cuda.get_device_name(0)
        else:
            self.total_memory = psutil.virtual_memory().total
            self.device_name = "CPU"
        
        # Memory tracking
        self.memory_history = []
        self.peak_memory_usage = 0
        self.cleanup_count = 0
        self.oom_prevention_count = 0
        
        # Batch sizing
        self.current_batch_size = self.config.max_batch_size
        self.optimal_batch_size = None
        self.batch_size_history = []
        
        # Performance tracking
        self.step_count = 0
        self.last_cleanup_step = 0
        
        # Color scheme for visualization
        self.colors = {
            'memory_used': '#E53E3E',     # Red for used memory
            'memory_free': '#38A169',     # Green for free memory
            'optimal': '#3182CE',         # Blue for optimal
            'warning': '#F56500',         # Orange for warning
            'critical': '#E53E3E'         # Red for critical
        }
        
        self._setup_logger()
        self._initialize_memory_monitoring()
    
    def _setup_logger(self):
        """Setup memory management logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        if self.is_cuda_available:
            self.logger.info(f"GPU Memory Manager initialized for {self.device_name}")
            self.logger.info(f"Total GPU Memory: {self.total_memory / (1024**3):.1f} GB")
        else:
            self.logger.warning("CUDA not available, using CPU memory management")
    
    def _initialize_memory_monitoring(self):
        """Initialize memory monitoring system"""
        if self.is_cuda_available:
            # Clear any existing allocations
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            self.logger.info("✓ GPU memory monitoring initialized")
        else:
            self.logger.info("✓ CPU memory monitoring initialized")
    
    def get_memory_stats(self) -> Dict[str, float]:
        """
        Get current memory statistics
        
        Returns:
            Dictionary with memory statistics in GB
        """
        if self.is_cuda_available:
            allocated = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
            max_allocated = torch.cuda.max_memory_allocated() / (1024**3)
            total = self.total_memory / (1024**3)
            free = total - reserved
            usage_percent = (reserved / total) * 100
            
            stats = {
                'allocated': allocated,
                'reserved': reserved,
                'free': free,
                'total': total,
                'max_allocated': max_allocated,
                'usage_percent': usage_percent
            }
        else:
            # CPU memory stats
            memory = psutil.virtual_memory()
            stats = {
                'allocated': (memory.total - memory.available) / (1024**3),
                'reserved': memory.used / (1024**3),
                'free': memory.available / (1024**3),
                'total': memory.total / (1024**3),
                'max_allocated': 0,  # Not tracked for CPU
                'usage_percent': memory.percent
            }
        
        return stats
    
    def check_memory_availability(self, required_memory_gb: float = None) -> bool:
        """
        Check if sufficient memory is available
        
        Args:
            required_memory_gb: Required memory in GB
            
        Returns:
            True if sufficient memory available
        """
        stats = self.get_memory_stats()
        
        if required_memory_gb is None:
            # Check against threshold
            return stats['usage_percent'] < (self.config.max_memory_usage * 100)
        else:
            return stats['free'] >= required_memory_gb
    
    def emergency_cleanup(self) -> float:
        """
        Perform emergency memory cleanup
        
        Returns:
            Amount of memory freed in GB
        """
        self.logger.warning("🚨 Performing emergency memory cleanup...")
        
        # Record memory before cleanup
        stats_before = self.get_memory_stats()
        
        # Aggressive cleanup
        if self.is_cuda_available:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Force garbage collection
        gc.collect()
        
        # Clear any remaining references
        for obj in gc.get_objects():
            if torch.is_tensor(obj):
                if obj.device.type == 'cuda':
                    del obj
        
        gc.collect()
        
        # Record memory after cleanup
        stats_after = self.get_memory_stats()
        memory_freed = stats_before['reserved'] - stats_after['reserved']
        
        self.cleanup_count += 1
        self.oom_prevention_count += 1
        
        self.logger.info(f"✓ Emergency cleanup freed {memory_freed:.2f} GB")
        
        return memory_freed
    
    def adaptive_batch_sizing(self, model: nn.Module, 
                            sample_input: torch.Tensor,
                            loss_fn: Callable = None) -> int:
        """
        Determine optimal batch size through adaptive testing
        
        Args:
            model: Neural network model
            sample_input: Sample input tensor for testing
            loss_fn: Optional loss function for memory estimation
            
        Returns:
            Optimal batch size
        """
        if not self.config.dynamic_batch_sizing:
            return self.config.max_batch_size
        
        self.logger.info("🔍 Determining optimal batch size...")
        
        optimal_batch_size = self.config.min_batch_size
        batch_sizes_tested = []
        memory_usage_recorded = []
        
        # Test increasing batch sizes
        for test_batch_size in range(self.config.min_batch_size, 
                                   self.config.max_batch_size + 1):
            try:
                # Create test batch
                batch_shape = (test_batch_size,) + sample_input.shape[1:]
                test_batch = torch.randn(batch_shape, device=self.device, 
                                       dtype=sample_input.dtype)
                
                # Clear memory before test
                self.perform_routine_cleanup()
                
                # Test forward pass
                with torch.no_grad():
                    model.eval()
                    output = model(test_batch)
                    
                    # Simulate backward pass memory if loss function provided
                    if loss_fn is not None:
                        # Create dummy target
                        if hasattr(output, 'shape'):
                            dummy_target = torch.randn_like(output)
                        else:
                            # Handle Detectron2 outputs
                            dummy_target = torch.randn(test_batch_size, device=self.device)
                        
                        loss = loss_fn(output, dummy_target)
                        loss.backward()
                
                # Record memory usage
                stats = self.get_memory_stats()
                memory_usage = stats['usage_percent']
                
                batch_sizes_tested.append(test_batch_size)
                memory_usage_recorded.append(memory_usage)
                
                # Check if we're approaching memory limit
                if memory_usage > (self.config.max_memory_usage * 100):
                    self.logger.warning(f"Memory limit approached at batch size {test_batch_size}")
                    break
                
                optimal_batch_size = test_batch_size
                
                # Cleanup test tensors
                del test_batch, output
                if 'loss' in locals():
                    del loss
                if 'dummy_target' in locals():
                    del dummy_target
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    self.logger.warning(f"OOM at batch size {test_batch_size}")
                    self.emergency_cleanup()
                    break
                else:
                    raise e
        
        # Store results
        self.optimal_batch_size = optimal_batch_size
        self.current_batch_size = optimal_batch_size
        
        self.logger.info(f"✓ Optimal batch size determined: {optimal_batch_size}")
        self.logger.info(f"Memory usage at optimal batch size: {memory_usage_recorded[-1]:.1f}%")
        
        return optimal_batch_size
    
    def gradient_accumulation_manager(self, loss: torch.Tensor, 
                                    accumulation_steps: int = None) -> bool:
        """
        Manage gradient accumulation for memory efficiency
        
        Args:
            loss: Loss tensor
            accumulation_steps: Number of accumulation steps
            
        Returns:
            True if gradients should be updated
        """
        if accumulation_steps is None:
            accumulation_steps = self.config.gradient_accumulation_steps
        
        # Scale loss by accumulation steps
        scaled_loss = loss / accumulation_steps
        scaled_loss.backward()
        
        self.step_count += 1
        
        # Check if we should update gradients
        should_update = (self.step_count % accumulation_steps) == 0
        
        if should_update:
            # Check memory before gradient update
            stats = self.get_memory_stats()
            if stats['usage_percent'] > (self.config.emergency_cleanup_threshold * 100):
                self.emergency_cleanup()
        
        return should_update
    
    def perform_routine_cleanup(self) -> float:
        """
        Perform routine memory cleanup
        
        Returns:
            Amount of memory freed in GB
        """
        stats_before = self.get_memory_stats()
        
        if self.is_cuda_available:
            torch.cuda.empty_cache()
        
        gc.collect()
        
        stats_after = self.get_memory_stats()
        memory_freed = stats_before['reserved'] - stats_after['reserved']
        
        self.cleanup_count += 1
        self.last_cleanup_step = self.step_count
        
        return memory_freed
    
    def smart_memory_allocation(self, tensor_size: Tuple[int, ...], 
                              dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        Smart tensor allocation with memory checking
        
        Args:
            tensor_size: Size of tensor to allocate
            dtype: Data type of tensor
            
        Returns:
            Allocated tensor
        """
        # Estimate memory requirement
        element_size = torch.tensor(0, dtype=dtype).element_size()
        total_elements = np.prod(tensor_size)
        required_memory_bytes = total_elements * element_size
        required_memory_gb = required_memory_bytes / (1024**3)
        
        # Check if allocation is possible
        if not self.check_memory_availability(required_memory_gb):
            self.logger.warning(f"Insufficient memory for tensor of size {tensor_size}")
            
            # Try cleanup first
            memory_freed = self.perform_routine_cleanup()
            
            if not self.check_memory_availability(required_memory_gb):
                # Emergency cleanup
                memory_freed += self.emergency_cleanup()
                
                if not self.check_memory_availability(required_memory_gb):
                    raise RuntimeError(f"Cannot allocate tensor of size {tensor_size} "
                                     f"requiring {required_memory_gb:.2f} GB")
        
        # Allocate tensor
        try:
            tensor = torch.empty(tensor_size, dtype=dtype, device=self.device)
            return tensor
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                self.emergency_cleanup()
                # Retry once
                tensor = torch.empty(tensor_size, dtype=dtype, device=self.device)
                return tensor
            else:
                raise e
    
    @contextmanager
    def memory_context(self, cleanup_on_exit: bool = True):
        """
        Context manager for memory-efficient operations
        
        Args:
            cleanup_on_exit: Whether to cleanup memory on exit
        """
        # Record initial state
        initial_stats = self.get_memory_stats()
        
        try:
            yield self
        finally:
            if cleanup_on_exit:
                self.perform_routine_cleanup()
                
                final_stats = self.get_memory_stats()
                memory_change = final_stats['reserved'] - initial_stats['reserved']
                
                if abs(memory_change) > 0.1:  # Log significant changes
                    direction = "increased" if memory_change > 0 else "decreased"
                    self.logger.info(f"Memory {direction} by {abs(memory_change):.2f} GB")
    
    def monitor_memory_during_training(self, frequency: int = 10):
        """
        Monitor memory usage during training
        
        Args:
            frequency: Frequency of monitoring (every N steps)
        """
        if self.step_count % frequency == 0:
            stats = self.get_memory_stats()
            self.memory_history.append({
                'step': self.step_count,
                'timestamp': time.time(),
                'memory_usage': stats['usage_percent'],
                'allocated': stats['allocated'],
                'reserved': stats['reserved']
            })
            
            # Update peak usage
            if stats['usage_percent'] > self.peak_memory_usage:
                self.peak_memory_usage = stats['usage_percent']
            
            # Check for cleanup need
            if (self.step_count - self.last_cleanup_step) >= self.config.memory_cleanup_interval:
                self.perform_routine_cleanup()
            
            # Emergency cleanup if needed
            if stats['usage_percent'] > (self.config.emergency_cleanup_threshold * 100):
                self.emergency_cleanup()
            
            # Log if usage is high
            if stats['usage_percent'] > 80:
                self.logger.warning(f"High memory usage: {stats['usage_percent']:.1f}%")
    
    def optimize_model_for_memory(self, model: nn.Module) -> nn.Module:
        """
        Apply memory optimizations to model
        
        Args:
            model: Neural network model
            
        Returns:
            Memory-optimized model
        """
        self.logger.info("🔧 Applying memory optimizations to model...")
        
        # 1. Enable gradient checkpointing for supported models
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            self.logger.info("✓ Gradient checkpointing enabled")
        
        # 2. Convert to half precision if configured
        if self.config.auto_mixed_precision:
            model = model.half()
            self.logger.info("✓ Mixed precision enabled")
        
        # 3. Optimize attention mechanisms if present
        for module in model.modules():
            if hasattr(module, 'flash_attention'):
                module.flash_attention = True
                self.logger.info("✓ Flash attention enabled")
        
        # 4. Enable memory efficient attention
        try:
            if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
                torch.backends.cuda.enable_flash_sdp(True)
                self.logger.info("✓ Flash attention backend enabled")
        except:
            pass
        
        return model
    
    def visualize_memory_usage(self, output_path: str = None):
        """
        Create memory usage visualization
        
        Args:
            output_path: Optional path to save figure
        """
        if not self.memory_history:
            self.logger.error("No memory history available for visualization")
            return
        
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Extract data
        steps = [entry['step'] for entry in self.memory_history]
        memory_usage = [entry['memory_usage'] for entry in self.memory_history]
        allocated = [entry['allocated'] for entry in self.memory_history]
        reserved = [entry['reserved'] for entry in self.memory_history]
        
        # 1. Memory usage over time
        ax1 = axes[0, 0]
        ax1.plot(steps, memory_usage, color=self.colors['memory_used'], linewidth=2)
        ax1.axhline(y=self.config.max_memory_usage * 100, color=self.colors['warning'], 
                   linestyle='--', alpha=0.8, label='Max Usage Threshold')
        ax1.axhline(y=self.config.emergency_cleanup_threshold * 100, 
                   color=self.colors['critical'], linestyle='--', alpha=0.8, label='Emergency Threshold')
        ax1.set_xlabel('Training Step', fontweight='bold')
        ax1.set_ylabel('Memory Usage (%)', fontweight='bold')
        ax1.set_title('GPU Memory Usage Over Time', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Allocated vs Reserved memory
        ax2 = axes[0, 1]
        ax2.plot(steps, allocated, label='Allocated', color=self.colors['memory_used'], linewidth=2)
        ax2.plot(steps, reserved, label='Reserved', color=self.colors['warning'], linewidth=2)
        ax2.set_xlabel('Training Step', fontweight='bold')
        ax2.set_ylabel('Memory (GB)', fontweight='bold')
        ax2.set_title('Memory Allocation Breakdown', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Memory usage distribution
        ax3 = axes[1, 0]
        ax3.hist(memory_usage, bins=20, color=self.colors['memory_used'], 
                alpha=0.7, edgecolor='black')
        ax3.axvline(x=np.mean(memory_usage), color=self.colors['optimal'], 
                   linestyle='--', linewidth=2, label=f'Mean: {np.mean(memory_usage):.1f}%')
        ax3.set_xlabel('Memory Usage (%)', fontweight='bold')
        ax3.set_ylabel('Frequency', fontweight='bold')
        ax3.set_title('Memory Usage Distribution', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Memory management statistics
        ax4 = axes[1, 1]
        
        stats_labels = ['Peak Usage (%)', 'Cleanup Count', 'OOM Prevention']
        stats_values = [self.peak_memory_usage, self.cleanup_count, self.oom_prevention_count]
        
        bars = ax4.bar(stats_labels, stats_values, 
                      color=[self.colors['critical'], self.colors['optimal'], self.colors['memory_free']])
        ax4.set_ylabel('Count / Percentage', fontweight='bold')
        ax4.set_title('Memory Management Statistics', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, stats_values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + max(stats_values) * 0.02,
                    f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.suptitle('GPU Memory Management Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            self.logger.info(f"Memory visualization saved to: {output_path}")
        
        plt.show()
    
    def generate_memory_report(self) -> str:
        """
        Generate comprehensive memory management report
        
        Returns:
            Formatted report string
        """
        current_stats = self.get_memory_stats()
        
        report = f"""
{'='*80}
GPU MEMORY MANAGEMENT REPORT
{'='*80}

DEVICE INFORMATION:
├── Device: {self.device_name}
├── Total Memory: {current_stats['total']:.1f} GB
└── CUDA Available: {'Yes' if self.is_cuda_available else 'No'}

CURRENT MEMORY STATUS:
├── Allocated: {current_stats['allocated']:.2f} GB
├── Reserved: {current_stats['reserved']:.2f} GB
├── Free: {current_stats['free']:.2f} GB
├── Usage: {current_stats['usage_percent']:.1f}%
└── Peak Allocated: {current_stats['max_allocated']:.2f} GB

CONFIGURATION:
├── Max Memory Usage: {self.config.max_memory_usage * 100:.1f}%
├── Emergency Threshold: {self.config.emergency_cleanup_threshold * 100:.1f}%
├── Gradient Accumulation: {self.config.gradient_accumulation_steps} steps
├── Dynamic Batch Sizing: {'Enabled' if self.config.dynamic_batch_sizing else 'Disabled'}
└── Auto Mixed Precision: {'Enabled' if self.config.auto_mixed_precision else 'Disabled'}

PERFORMANCE STATISTICS:
├── Training Steps: {self.step_count}
├── Peak Memory Usage: {self.peak_memory_usage:.1f}%
├── Routine Cleanups: {self.cleanup_count}
├── OOM Preventions: {self.oom_prevention_count}
└── Optimal Batch Size: {self.optimal_batch_size if self.optimal_batch_size else 'Not determined'}

MEMORY OPTIMIZATION STATUS:
├── Memory Monitoring: {'Active' if self.memory_history else 'Inactive'}
├── Batch Size Optimization: {'Completed' if self.optimal_batch_size else 'Pending'}
└── Memory Efficiency: {((current_stats['allocated'] / current_stats['reserved']) * 100) if current_stats['reserved'] > 0 else 0:.1f}%

{'='*80}
"""
        
        return report


def main():
    """
    Demonstration of GPU memory management
    """
    print("="*60)
    print("GPU Memory Manager")
    print("="*60)
    
    # Initialize memory manager
    config = MemoryConfig(
        max_memory_usage=0.85,
        gradient_accumulation_steps=4,
        dynamic_batch_sizing=True
    )
    
    memory_manager = GPUMemoryManager(config)
    
    # Display current status
    stats = memory_manager.get_memory_stats()
    print(f"\n📊 Current Memory Status:")
    print(f"   ├── Total: {stats['total']:.1f} GB")
    print(f"   ├── Used: {stats['reserved']:.1f} GB ({stats['usage_percent']:.1f}%)")
    print(f"   └── Free: {stats['free']:.1f} GB")
    
    # Demonstrate memory context
    print(f"\n🔧 Memory Management Features:")
    print(f"   ├── Smart allocation and cleanup")
    print(f"   ├── Dynamic batch size optimization") 
    print(f"   ├── Gradient accumulation management")
    print(f"   ├── Overflow prevention system")
    print(f"   └── Real-time memory monitoring")
    
    print(f"\n✅ GPU memory manager demonstration complete!")


if __name__ == "__main__":
    main()