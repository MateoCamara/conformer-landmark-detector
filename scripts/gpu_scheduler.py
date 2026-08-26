"""
Multi-GPU Job Scheduler for running experiments in parallel.

Distributes experiments across available GPUs and automatically starts
new experiments when GPUs become free.

Usage:
    python scripts/gpu_scheduler.py --experiments architecture features
    python scripts/gpu_scheduler.py --experiments all --gpus 0,1,2,3
    python scripts/gpu_scheduler.py --experiments per_landmark --gpus 0,1 --wandb
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import subprocess
import time
import json
import os
from datetime import datetime
from collections import deque
from threading import Thread, Lock
from typing import List, Dict, Optional
import signal

# Try to import GPUtil for better GPU monitoring
try:
    import GPUtil
    GPUTIL_AVAILABLE = True
except ImportError:
    GPUTIL_AVAILABLE = False


class GPUMonitor:
    """Monitor GPU availability and memory usage."""

    def __init__(self, gpu_ids: List[int] = None):
        """
        Initialize GPU monitor.

        Args:
            gpu_ids: List of GPU IDs to use (None = all available)
        """
        import torch
        self.num_gpus = torch.cuda.device_count()

        if gpu_ids is None:
            self.gpu_ids = list(range(self.num_gpus))
        else:
            self.gpu_ids = [g for g in gpu_ids if g < self.num_gpus]

        print(f"GPU Monitor initialized with {len(self.gpu_ids)} GPUs: {self.gpu_ids}")

    def get_free_memory(self, gpu_id: int) -> float:
        """Get free memory on a GPU in GB."""
        if GPUTIL_AVAILABLE:
            gpus = GPUtil.getGPUs()
            if gpu_id < len(gpus):
                return gpus[gpu_id].memoryFree / 1024  # Convert MB to GB
        # Fallback: use nvidia-smi
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,nounits,noheader', f'--id={gpu_id}'],
                capture_output=True, text=True
            )
            return int(result.stdout.strip()) / 1024  # Convert MB to GB
        except:
            return 0

    def is_gpu_available(self, gpu_id: int, min_free_memory_gb: float = 10.0) -> bool:
        """Check if a GPU has enough free memory."""
        free_mem = self.get_free_memory(gpu_id)
        return free_mem >= min_free_memory_gb

    def get_available_gpus(self, min_free_memory_gb: float = 10.0) -> List[int]:
        """Get list of GPUs with enough free memory."""
        available = []
        for gpu_id in self.gpu_ids:
            if self.is_gpu_available(gpu_id, min_free_memory_gb):
                available.append(gpu_id)
        return available


class ExperimentRunner:
    """Run an experiment on a specific GPU."""

    def __init__(
        self,
        experiment_name: str,
        config_path: str,
        gpu_id: int,
        output_dir: Path,
        use_wandb: bool = False,
        wandb_project: str = 'landmark-detection',
        script: str = 'train.py'
    ):
        self.experiment_name = experiment_name
        self.config_path = config_path
        self.script = script
        self.gpu_id = gpu_id
        self.output_dir = output_dir
        self.use_wandb = use_wandb
        self.wandb_project = wandb_project
        self.process = None
        self.start_time = None
        self.end_time = None
        self.status = 'pending'  # pending, running, completed, failed
        self.return_code = None

    def start(self):
        """Start the experiment."""
        # Build command
        # Note: We use cuda:0 because CUDA_VISIBLE_DEVICES makes only one GPU visible
        cmd = [
            'python', f'scripts/{self.script}',
            '--config', self.config_path,
            '--device', 'cuda:0'
        ]
        if self.use_wandb:
            cmd.extend(['--wandb', '--wandb-project', self.wandb_project])

        # Set environment variable for CUDA - this makes only the target GPU visible as cuda:0
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(self.gpu_id)

        # Create log file
        log_file = self.output_dir / f'{self.experiment_name}_gpu{self.gpu_id}.log'

        print(f"[GPU {self.gpu_id}] Starting: {self.experiment_name}")
        print(f"  Log: {log_file}")

        with open(log_file, 'w') as f:
            self.process = subprocess.Popen(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=Path(__file__).parent.parent
            )

        self.start_time = datetime.now()
        self.status = 'running'

    def check_status(self) -> str:
        """Check if experiment is still running."""
        if self.process is None:
            return self.status

        poll = self.process.poll()
        if poll is None:
            return 'running'
        else:
            self.end_time = datetime.now()
            self.return_code = poll
            if poll == 0:
                self.status = 'completed'
            else:
                self.status = 'failed'
            return self.status

    def get_runtime(self) -> float:
        """Get runtime in minutes."""
        if self.start_time is None:
            return 0
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds() / 60


class GPUScheduler:
    """Schedule experiments across multiple GPUs."""

    def __init__(
        self,
        gpu_ids: List[int] = None,
        min_free_memory_gb: float = 10.0,
        use_wandb: bool = False,
        wandb_project: str = 'landmark-detection',
        check_interval: int = 30
    ):
        self.gpu_monitor = GPUMonitor(gpu_ids)
        self.min_free_memory_gb = min_free_memory_gb
        self.use_wandb = use_wandb
        self.wandb_project = wandb_project
        self.check_interval = check_interval

        self.experiment_queue = deque()
        self.running_experiments: Dict[int, ExperimentRunner] = {}  # gpu_id -> runner
        self.completed_experiments: List[ExperimentRunner] = []

        self.output_dir = Path('outputs/scheduler_logs')
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.lock = Lock()
        self.stop_requested = False

        # Handle Ctrl+C gracefully
        signal.signal(signal.SIGINT, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handle interrupt signal."""
        print("\n\nInterrupt received. Stopping scheduler...")
        self.stop_requested = True

    def add_experiments(self, experiments: List[Dict]):
        """Add experiments to the queue."""
        for exp in experiments:
            self.experiment_queue.append(exp)
        print(f"Added {len(experiments)} experiments to queue")

    def _assign_experiment_to_gpu(self, gpu_id: int):
        """Assign next experiment from queue to a GPU."""
        if not self.experiment_queue:
            return

        exp = self.experiment_queue.popleft()

        runner = ExperimentRunner(
            experiment_name=exp['name'],
            config_path=exp['config_path'],
            script=exp.get('script', 'train.py'),
            gpu_id=gpu_id,
            output_dir=self.output_dir,
            use_wandb=self.use_wandb,
            wandb_project=self.wandb_project
        )

        runner.start()
        self.running_experiments[gpu_id] = runner

    def _check_running_experiments(self):
        """Check status of running experiments."""
        finished_gpus = []

        for gpu_id, runner in self.running_experiments.items():
            status = runner.check_status()

            if status != 'running':
                finished_gpus.append(gpu_id)
                self.completed_experiments.append(runner)
                runtime = runner.get_runtime()
                print(f"\n[GPU {gpu_id}] {runner.experiment_name}: {status.upper()} ({runtime:.1f} min)")

        # Remove finished experiments
        for gpu_id in finished_gpus:
            del self.running_experiments[gpu_id]

    def run(self):
        """Main scheduler loop."""
        print("\n" + "=" * 60)
        print("GPU SCHEDULER STARTED")
        print("=" * 60)
        print(f"Experiments in queue: {len(self.experiment_queue)}")
        print(f"Available GPUs: {self.gpu_monitor.gpu_ids}")
        print(f"W&B logging: {'enabled' if self.use_wandb else 'disabled'}")
        print(f"Check interval: {self.check_interval}s")
        print("=" * 60)

        start_time = datetime.now()

        while not self.stop_requested:
            with self.lock:
                # Check running experiments
                self._check_running_experiments()

                # If queue is empty and nothing running, we're done
                if not self.experiment_queue and not self.running_experiments:
                    break

                # Find available GPUs
                available_gpus = self.gpu_monitor.get_available_gpus(self.min_free_memory_gb)

                # Filter out GPUs that are already running experiments
                free_gpus = [g for g in available_gpus if g not in self.running_experiments]

                # Assign experiments to free GPUs
                for gpu_id in free_gpus:
                    if self.experiment_queue:
                        self._assign_experiment_to_gpu(gpu_id)

            # Status update
            self._print_status()

            # Wait before next check
            time.sleep(self.check_interval)

        # Final status
        elapsed = (datetime.now() - start_time).total_seconds() / 60
        self._print_final_summary(elapsed)

    def _print_status(self):
        """Print current status."""
        running = [f"{r.experiment_name}(GPU{g})" for g, r in self.running_experiments.items()]
        print(f"\r[Queue: {len(self.experiment_queue)} | Running: {len(running)} | Done: {len(self.completed_experiments)}] {', '.join(running)[:50]}", end='', flush=True)

    def _print_final_summary(self, elapsed_minutes: float):
        """Print final summary."""
        print("\n\n" + "=" * 60)
        print("SCHEDULER SUMMARY")
        print("=" * 60)
        print(f"Total time: {elapsed_minutes:.1f} minutes")
        print(f"Experiments completed: {len(self.completed_experiments)}")

        # Results by status
        completed = [e for e in self.completed_experiments if e.status == 'completed']
        failed = [e for e in self.completed_experiments if e.status == 'failed']

        print(f"\nSuccessful: {len(completed)}")
        for exp in completed:
            print(f"  - {exp.experiment_name} ({exp.get_runtime():.1f} min)")

        if failed:
            print(f"\nFailed: {len(failed)}")
            for exp in failed:
                print(f"  - {exp.experiment_name} (exit code: {exp.return_code})")

        # Save results
        results = {
            'total_time_minutes': elapsed_minutes,
            'completed': [{'name': e.experiment_name, 'runtime_min': e.get_runtime()} for e in completed],
            'failed': [{'name': e.experiment_name, 'return_code': e.return_code} for e in failed],
            'remaining_queue': list(self.experiment_queue)
        }

        results_file = self.output_dir / f'scheduler_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {results_file}")


def get_experiment_configs(experiment_groups: List[str]) -> List[Dict]:
    """Get experiment configurations for the given groups."""
    from run_experiments import EXPERIMENTS, EXPERIMENT_GROUPS, create_config_file

    experiments = []
    seen = set()

    for group in experiment_groups:
        if group in EXPERIMENT_GROUPS:
            exp_names = EXPERIMENT_GROUPS[group]
        elif group in EXPERIMENTS:
            exp_names = [group]
        else:
            print(f"Warning: Unknown experiment/group: {group}")
            continue

        for name in exp_names:
            if name in seen:
                continue
            seen.add(name)

            # Respect predefined config files (e.g. pretraining experiments);
            # otherwise generate the config from the experiment's overrides
            if 'config_file' in EXPERIMENTS[name]:
                config_path = Path(EXPERIMENTS[name]['config_file'])
            else:
                config_dir = Path('configs/experiments')
                config_dir.mkdir(parents=True, exist_ok=True)
                config_path = create_config_file(name, EXPERIMENTS[name]['config'], config_dir)

            experiments.append({
                'name': name,
                'config_path': str(config_path),
                'script': EXPERIMENTS[name].get('script', 'train.py'),
                'description': EXPERIMENTS[name]['description']
            })

    return experiments


def main():
    parser = argparse.ArgumentParser(description='Multi-GPU experiment scheduler')
    parser.add_argument('--experiments', type=str, nargs='+', required=True,
                        help='Experiment names or group names to run')
    parser.add_argument('--gpus', type=str, default=None,
                        help='Comma-separated GPU IDs (default: all available)')
    parser.add_argument('--min-memory', type=float, default=10.0,
                        help='Minimum free GPU memory in GB to start experiment')
    parser.add_argument('--wandb', action='store_true', help='Enable W&B logging')
    parser.add_argument('--wandb-project', type=str, default='landmark-detection',
                        help='W&B project name')
    parser.add_argument('--check-interval', type=int, default=30,
                        help='Seconds between status checks')
    parser.add_argument('--list', action='store_true', help='List experiments and exit')
    args = parser.parse_args()

    # Parse GPU IDs
    gpu_ids = None
    if args.gpus:
        gpu_ids = [int(g.strip()) for g in args.gpus.split(',')]

    # Get experiment configs
    experiments = get_experiment_configs(args.experiments)

    if args.list:
        print(f"\nExperiments to run ({len(experiments)}):")
        for exp in experiments:
            print(f"  - {exp['name']}: {exp['description']}")
        return

    if not experiments:
        print("No experiments to run!")
        return

    print(f"\nWill run {len(experiments)} experiments:")
    for exp in experiments:
        print(f"  - {exp['name']}")

    # Create and run scheduler
    scheduler = GPUScheduler(
        gpu_ids=gpu_ids,
        min_free_memory_gb=args.min_memory,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        check_interval=args.check_interval
    )

    scheduler.add_experiments(experiments)
    scheduler.run()


if __name__ == '__main__':
    main()
