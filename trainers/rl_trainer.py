import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, Subset
from typing import Dict, List, Optional
import time
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.expandable_resnet import ExpandableResNet
from buffers.replay_buffer import ReplayBuffer
from agents.rl_agent import ContinualLearningAgent
from utils.metrics import MetricsTracker, AMCATester, evaluate_model, compute_model_size
from utils.losses import ClassBalancedLoss


def check_model_health(model: nn.Module, name: str = "Model") -> bool:
    """Check if model has NaN or Inf weights."""
    has_nan = False
    has_inf = False
    for param_name, param in model.named_parameters():
        if torch.isnan(param).any():
            print(f"[WARNING] {name}: NaN detected in {param_name}")
            has_nan = True
        if torch.isinf(param).any():
            print(f"[WARNING] {name}: Inf detected in {param_name}")
            has_inf = True
    if has_nan or has_inf:
        print(f"[ERROR] {name} weights are corrupted!")
        return False
    return True


class RLContinualLearner:
    """
    RL-Based Continual Learning Trainer with AMP Support.
    """
    
    def __init__(
        self,
        model: ExpandableResNet,
        rl_agent: ContinualLearningAgent,
        replay_buffer: ReplayBuffer,
        config: Dict,
        device: str = 'cuda',
        use_amca: bool = False
    ):
        self.device = device
        
        # Use Channels Last memory format
        if self.device == 'cuda':
            self.model = model.to(device, memory_format=torch.channels_last)
        else:
            self.model = model.to(device)
            
        self.rl_agent = rl_agent
        self.replay_buffer = replay_buffer
        self.config = config
        self.use_amca = use_amca
        
        # Initialize AMP Scaler
        self.use_amp = config['training'].get('use_amp', False) and (device == 'cuda')
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp, init_scale=2048.0)
        if self.use_amp:
            print("Automatic Mixed Precision (AMP) enabled.")

        # Initialize metrics tracker
        self.metrics = MetricsTracker(
            num_tasks=config['benchmark']['num_tasks']
        )
        
        # Initialize AMCA tester for CLAD-C
        if use_amca:
            num_classes = config['benchmark'].get('total_classes', 7)
            self.amca_tester = AMCATester(num_classes=num_classes)
        else:
            self.amca_tester = None
        
        # Training config
        self.epochs_per_task = config['training']['epochs_per_task']
        self.learning_rate = config['training']['learning_rate']
        self.optimizer_name = config['training']['optimizer']
        self.weight_decay = config['training']['weight_decay']
        self.eval_frequency = config['training'].get('eval_frequency', 5)
        self.rl_decision_frequency_epochs = config['training'].get('rl_decision_frequency_epochs', 5)
        
        self.optimizer = None
        self.criterion = None
        
        self.task_actions = {}
       
       # Penalty for expansion when parameters surpass the upper bound
        self.expand_layer_budget_penalty = 50.0
        
        replay_enabled = config.get('replay_buffer', {}).get('enabled', True)
        self.rl_agent.set_replay_buffer_enabled(replay_enabled)
        
    def _create_optimizer(self, learning_rate: Optional[float] = None):
        """Create optimizer for current trainable parameters."""
        lr = self.learning_rate if learning_rate is None else learning_rate
        use_fused = (self.device == 'cuda')
        extra_args = {}
        if use_fused:
            extra_args['fused'] = True

        if self.optimizer_name.lower() != 'adamw':
            raise ValueError(
                f"Unsupported optimizer '{self.optimizer_name}'. Only 'adamw' is supported."
            )

        self.optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            weight_decay=self.weight_decay,
            eps=1e-8,
            **extra_args
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=self.epochs_per_task,
            eta_min=self.learning_rate * 0.01
        )

    def _refresh_optimizer_scheduler(self, reason: str):
        """
        Rebuild optimizer/scheduler after architecture parameter changes
        (e.g., expand/freeze), preserving current LR and scheduler progress.
        """
        current_lr = self.learning_rate
        if self.optimizer is not None and len(self.optimizer.param_groups) > 0:
            current_lr = self.optimizer.param_groups[0].get('lr', self.learning_rate)

        scheduler_state = None
        if hasattr(self, 'scheduler') and self.scheduler is not None:
            scheduler_state = self.scheduler.state_dict()

        self._create_optimizer(learning_rate=current_lr)

        if scheduler_state is not None:
            try:
                self.scheduler.load_state_dict(scheduler_state)
            except Exception as e:
                print(f"[WARNING] Could not restore scheduler state after {reason}: {e}")

        # Keep optimizer LR aligned with the pre-refresh value.
        for group in self.optimizer.param_groups:
            group['lr'] = current_lr
    
    def train_task(self, task_id: int, train_loader: DataLoader, test_loaders: List[DataLoader]):
        """Train on a single task."""
        print(f"\n{'='*60}")
        print(f"Training Task {task_id}")
        print(f"{'='*60}\n")
        
        if not check_model_health(self.model, f"Task {task_id} start"):
            print(f"[CRITICAL] Model corrupted before Task {task_id}! Training may fail.")
        
        task_start_time = time.time()
        
        if self.model.fc is None:
            num_classes = self._get_num_classes(train_loader)
            self.model.add_task_head(num_classes)
            print(f"Created shared classifier with {num_classes} classes")
        
        self._create_optimizer()
        
        # --- Class Balanced Loss Setup ---
        print("Calculating class counts for Class Balanced Loss")
        if hasattr(train_loader.dataset, 'targets'):
            all_labels = train_loader.dataset.targets
            if isinstance(all_labels, list) and len(all_labels) > 0 and torch.is_tensor(all_labels[0]):
                all_labels = [l.item() for l in all_labels]
            
            num_classes = self.config['benchmark'].get('total_classes', 7)
            class_counts = [all_labels.count(i) for i in range(num_classes)]
        else:
            class_counts_dict = {}
            for batch_idx, (_, labels) in enumerate(train_loader):
                labels = labels.cpu().numpy()
                for label in labels:
                    class_counts_dict[label] = class_counts_dict.get(label, 0) + 1
                if batch_idx >= 100: break
            num_classes = self.config['benchmark'].get('total_classes', 7)
            class_counts = [class_counts_dict.get(i, 0) for i in range(num_classes)]
        
        safe_counts = [c if c > 0 else 1 for c in class_counts]
        self.criterion = ClassBalancedLoss(
            class_counts=safe_counts, 
            beta=self.config['training'].get('cb_beta', 0.9999)
        ).to(self.device)
        
        if hasattr(self.criterion, 'weights'):
            self.criterion.weights[0] = 0.0
            
        # Reuse one loader for all evals in this task
        all_test_datasets = []
        for tid in range(task_id + 1):
            if tid < len(test_loaders) and test_loaders[tid] is not None:
                all_test_datasets.append(test_loaders[tid].dataset)
        
        cached_test_loader = None
        cached_location_loaders = None
        if all_test_datasets:
            combined_test_dataset = ConcatDataset(all_test_datasets)
            data_loading_config = self.config.get('data_loading', {})
            num_workers = min(data_loading_config.get('num_workers', 4), 8)
            
            cached_test_loader = DataLoader(
                combined_test_dataset,
                batch_size=128,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=data_loading_config.get('pin_memory', True),
                prefetch_factor=2 if num_workers > 0 else None,
                persistent_workers=True if num_workers > 0 else False
            )

            cached_location_loaders = self._build_location_loaders(
                combined_test_dataset=combined_test_dataset,
                batch_size=128,
                num_workers=num_workers,
                pin_memory=data_loading_config.get('pin_memory', True)
            )

        # --- Training Loop ---
        replay_candidates = {'images': [], 'labels': [], 'logits': []} # Logits added for re-use
        
        for epoch in range(self.epochs_per_task):
            is_last_epoch = (epoch == self.epochs_per_task - 1)
            collection_dict = replay_candidates if is_last_epoch else None
            
            self._train_epoch(task_id, train_loader, epoch, collection_dict)
            
            # Evaluations
            if (epoch + 1) % self.eval_frequency == 0 or is_last_epoch:
                print(f"\nEpoch {epoch + 1}/{self.epochs_per_task} - Evaluating")
                self._evaluate_and_update_metrics(
                    task_id,
                    cached_test_loader,
                    location_loaders=cached_location_loaders,
                    run_amca=False
                )
            
            # RL Decisions
            if (epoch + 1) % self.rl_decision_frequency_epochs == 0 and not is_last_epoch:
                print(f"\n--- RL Decision Point (Epoch {epoch + 1}) ---")
                if (epoch + 1) % self.eval_frequency != 0:
                    self._evaluate_and_update_metrics(
                        task_id,
                        cached_test_loader,
                        location_loaders=cached_location_loaders,
                        run_amca=False
                    )
                
                action = self._make_rl_decision(task_id)
                if task_id not in self.task_actions:
                    self.task_actions[task_id] = []
                self.task_actions[task_id].append((epoch + 1, action))
        
        # --- Replay Buffer Update ---
        replay_enabled = self.config.get('replay_buffer', {}).get('enabled', True)
        if replay_enabled:
            if len(replay_candidates['images']) > 0:
                self._update_replay_buffer_from_memory(task_id, replay_candidates)
            else:
                self._update_replay_buffer(task_id, train_loader)
        
        # Final RL Decision
        print(f"\n--- Final RL Decision (After Task {task_id}) ---")
        action = self._make_rl_decision(task_id)
        if task_id not in self.task_actions:
            self.task_actions[task_id] = []
        self.task_actions[task_id].append(('final', action))
        
        # Final Full Evaluation
        print(f"\nFinal evaluation after task {task_id}:")
        self._evaluate_and_update_metrics(
            task_id,
            cached_test_loader,
            location_loaders=cached_location_loaders,
            run_amca=True
        )

        # Record full task compute time (training + replay + final evaluation)
        task_elapsed_time = time.time() - task_start_time
        self.metrics.record_task_time(task_id, task_elapsed_time)
        self.metrics.update_compute_cost(task_elapsed_time)
        print(f"\nTask {task_id} compute time: {task_elapsed_time:.2f} seconds\n")
        
        self.metrics.print_summary(task_id)
        if self.use_amca and self.amca_tester is not None:
            self.amca_tester.print_summary()
    
    def _train_epoch(self, task_id: int, train_loader: DataLoader, epoch: int, collection_dict: Optional[Dict] = None):
        """Train for one epoch with Batched Replay and Logit Capture."""
        from tqdm import tqdm
        
        self.model.train()
        # Keep explicitly frozen modules in eval mode so BN stats do not drift.
        for module_name in getattr(self.model, 'frozen_modules', set()):
            if hasattr(self.model, module_name):
                getattr(self.model, module_name).eval()

        total_loss = 0.0
        correct = 0
        total = 0
        
        training_config = self.config.get('training', {})
        use_gradient_accumulation = training_config.get('use_gradient_accumulation', False)
        accumulation_steps = training_config.get('accumulation_steps', 1) if use_gradient_accumulation else 1
        
        self.optimizer.zero_grad(set_to_none=True)
        
        pbar = tqdm(enumerate(train_loader), total=len(train_loader),
                    desc=f"Epoch {epoch + 1}", 
                    bar_format='{l_bar}{bar:30}{r_bar}{bar:-10b}')
        
        collected_count = 0
        samples_per_class_limit = self.config['replay_buffer'].get('samples_per_class', 200)
        collection_limit = samples_per_class_limit * 7 

        for batch_idx, (images, labels) in pbar:
            try:
                if self.device == 'cuda':
                    images = images.to(self.device, non_blocking=True, memory_format=torch.channels_last)
                else:
                    images = images.to(self.device, non_blocking=True)
                
                labels = labels.to(self.device, non_blocking=True)
                
                # Logic to capture logits for replay reuse
                capture_outputs = False
                if collection_dict is not None and collected_count < collection_limit:
                    if batch_idx < 20: 
                        capture_outputs = True

                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    outputs = self.model(images)
                
                if capture_outputs:
                    collection_dict['images'].append(images.detach().cpu())
                    collection_dict['labels'].append(labels.detach().cpu())
                    collection_dict['logits'].append(outputs.detach().cpu())
                    collected_count += images.size(0)

                outputs_float = outputs.float()
                
                if self.criterion is not None:
                    loss = self.criterion(outputs_float, labels)
                else:
                    loss = F.cross_entropy(outputs_float, labels)
            
                replay_enabled = self.config.get('replay_buffer', {}).get('enabled', True)
                if replay_enabled and len(self.replay_buffer) > 0:
                    replay_batch_size = self.config['replay_buffer'].get('replay_batch_size', 32)
                    replay_batch = self.replay_buffer.get_batch(
                        batch_size=min(replay_batch_size, len(self.replay_buffer))
                    )
                    
                    if replay_batch is not None:
                        if self.device == 'cuda':
                            r_imgs = replay_batch['images'].to(self.device, non_blocking=True, memory_format=torch.channels_last)
                        else:
                            r_imgs = replay_batch['images'].to(self.device, non_blocking=True)
                        
                        r_lbls = replay_batch['labels'].to(self.device, non_blocking=True)
                        
                        with torch.amp.autocast('cuda', enabled=self.use_amp):
                            r_out = self.model(r_imgs)
                            
                        loss += 0.5 * F.cross_entropy(r_out.float(), r_lbls)
                        
                        if replay_batch['soft_targets'] is not None:
                            soft_targets = replay_batch['soft_targets'].to(self.device, non_blocking=True).float()
                            
                            # Logits already computed in r_out usually, but we check structure differences.
                            # Re-using r_out for distillation if it matches soft_target shape
                            if r_out.size(1) == soft_targets.size(1):
                                r_out_dist = r_out
                            else:
                                with torch.amp.autocast('cuda', enabled=self.use_amp):
                                    r_out_dist = self.model(r_imgs)
                                
                            log_probs = F.log_softmax(r_out_dist.float() / self.replay_buffer.distillation_temp, dim=1)
                            loss += 0.3 * F.kl_div(log_probs, soft_targets, reduction='batchmean')

                loss = loss / accumulation_steps
                self.scaler.scale(loss).backward()
                
                if (batch_idx + 1) % accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                    
            except RuntimeError as e:
                if "cuDNN" in str(e) or "CUDA" in str(e):
                    torch.cuda.empty_cache()
                    print(f"\nSkipped batch {batch_idx} due to CUDA error: {e}")
                    self.optimizer.zero_grad(set_to_none=True)
                    continue
                else:
                    raise
            
            loss_val = loss.item() * accumulation_steps if torch.is_tensor(loss) else 0.0
            total_loss += loss_val
            _, predicted = outputs_float.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'loss': f'{total_loss/(batch_idx+1):.4f}', 'acc': f'{100.*correct/total:.2f}%'})
        
        if (batch_idx + 1) % accumulation_steps != 0:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

        if hasattr(self, 'scheduler'):
            self.scheduler.step()

    def _update_replay_buffer_from_memory(self, task_id: int, collected_data: Dict):
        """Optimized update using pre-computed logits."""
        if not collected_data['images']:
            print("No samples collected for replay buffer!")
            return

        print(f"\nUpdating replay buffer for task {task_id} (from memory)")
        
        all_images = torch.cat(collected_data['images'], dim=0)
        all_labels = torch.cat(collected_data['labels'], dim=0)
        
        # Use pre-computed logits
        if 'logits' in collected_data and len(collected_data['logits']) > 0:
            all_logits = torch.cat(collected_data['logits'], dim=0)
            soft_targets = F.softmax(all_logits.float() / self.replay_buffer.distillation_temp, dim=1)
        else:
            print("Computing logits (fallback)")
            self.model.eval()
            soft_targets_list = []
            batch_size = 128
            
            with torch.no_grad():
                for i in range(0, len(all_images), batch_size):
                    batch_imgs = all_images[i:i+batch_size]
                    if self.device == 'cuda':
                        batch_imgs = batch_imgs.to(self.device, non_blocking=True, memory_format=torch.channels_last)
                    else:
                        batch_imgs = batch_imgs.to(self.device)
                    
                    with torch.amp.autocast('cuda', enabled=self.use_amp):
                        outputs = self.model(batch_imgs)
                        soft = F.softmax(outputs.float() / self.replay_buffer.distillation_temp, dim=1)
                    
                    soft_targets_list.append(soft.cpu())
            soft_targets = torch.cat(soft_targets_list, dim=0)
        
        self.replay_buffer.add_samples(all_images, all_labels, task_id, soft_targets)
        print(f"Buffer updated.")

    def _update_replay_buffer(self, task_id: int, train_loader: DataLoader):
        """Fallback method."""
        print(f"\n[Fallback] Updating replay buffer by re-scanning dataset")
        all_images = []
        all_labels = []
        for i, (images, labels) in enumerate(train_loader):
            all_images.append(images)
            all_labels.append(labels)
            if i >= 10: break
            
        if all_images:
            imgs = torch.cat(all_images)
            lbls = torch.cat(all_labels)
            self._update_replay_buffer_from_memory(task_id, {'images': [imgs], 'labels': [lbls], 'logits': []})

    def _resolve_location_for_dataset_index(self, dataset, idx: int):
        """Resolve location string for an index from wrapped/concat/subset datasets."""
        if hasattr(dataset, 'get_location'):
            return dataset.get_location(idx)

        if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):
            parent_idx = dataset.indices[idx]
            return self._resolve_location_for_dataset_index(dataset.dataset, parent_idx)

        if hasattr(dataset, 'datasets'):
            sample_idx = idx
            for d in dataset.datasets:
                if sample_idx < len(d):
                    return self._resolve_location_for_dataset_index(d, sample_idx)
                sample_idx -= len(d)

        return None

    def _build_location_loaders(self, combined_test_dataset, batch_size: int, num_workers: int, pin_memory: bool):
        """Create per-location dataloaders from the same official validation split."""
        location_indices = {
            'Citystreet': [],
            'Countryroad': [],
            'Highway': []
        }

        for idx in range(len(combined_test_dataset)):
            location = self._resolve_location_for_dataset_index(combined_test_dataset, idx)
            if location in location_indices:
                location_indices[location].append(idx)

        location_loaders = {}
        for location, indices in location_indices.items():
            if not indices:
                continue
            subset = Subset(combined_test_dataset, indices)
            location_loaders[location] = DataLoader(
                subset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                prefetch_factor=2 if num_workers > 0 else None,
                persistent_workers=True if num_workers > 0 else False
            )
        return location_loaders

    def _evaluate_and_update_metrics(
        self,
        task_id: int,
        test_loader: DataLoader,
        location_loaders: Optional[Dict[str, DataLoader]] = None,
        run_amca: bool = True
    ):
        # Uses persistent loader
        if test_loader is None: return

        try:
            # Standard Evaluation
            overall_accuracy, per_class_acc = evaluate_model(
                self.model, test_loader, task_id=task_id, device=self.device, return_per_class=True
            )
            self.metrics.update_accuracy(task_id, overall_accuracy, per_class_acc)

            # Per-location evaluation (validation split, grouped by location)
            if location_loaders:
                for location, loader in location_loaders.items():
                    loc_acc, loc_per_class = evaluate_model(
                        self.model, loader, task_id=task_id, device=self.device, return_per_class=True
                    )
                    self.metrics.update_location_accuracy(
                        task_id=task_id,
                        location=location,
                        accuracy=loc_acc,
                        class_accuracies=loc_per_class
                    )
            
            # AMCA Logic
            if self.use_amca and self.amca_tester:
                if run_amca:
                    try:
                        amca_results = self.amca_tester.evaluate(self.model, test_loader, device=self.device)
                        print(f"MCA: {amca_results['mean_class_accuracy']:.4f}, AMCA: {self.amca_tester.compute_amca():.4f}")
                    except Exception as e:
                        print(f"AMCA error: {e}")
                        self.amca_tester.mean_class_accuracies.append(0.0)
                else:
                    if per_class_acc:
                        mca = sum(per_class_acc.values()) / len(per_class_acc)
                        print(f"Current MCA: {mca:.4f}")
                    else:
                        print("MCA: N/A")
        except Exception as e:
            print(f"[ERROR] Evaluation failed: {e}")
        
        model_stats = compute_model_size(self.model)
        buffer_memory = self.replay_buffer.get_memory_size()
        self.metrics.update_memory(model_stats['total_mb'] + buffer_memory)
        
        self.metrics.update_num_parameters(int(model_stats['num_params']))
    def _make_rl_decision(self, task_id: int):
        print(f"\n{'='*60}\nRL Agent Decision Making\n{'='*60}")
        
        avg_acc = self.metrics.get_average_accuracy(task_id)
        forgetting = self.metrics.get_forgetting(task_id)
        memory_mb = self.metrics.get_current_memory()
        compute_cost = self.metrics.get_total_compute_cost()
        num_params = self.model.get_num_parameters()
        replay_enabled = self.config.get('replay_buffer', {}).get('enabled', True)
        buffer_is_full = replay_enabled and (len(self.replay_buffer) >= self.replay_buffer.max_size)

        prev_metrics = {
            'accuracy': avg_acc,
            'forgetting': forgetting,
            'memory_mb': memory_mb,
            'compute_cost': compute_cost,
            'task_id': task_id,
            'num_params': num_params
        }
        
        action_id, action_name = self.rl_agent.select_action(
            accuracy=avg_acc, forgetting=forgetting, memory_mb=memory_mb, 
            compute_cost=compute_cost, task_id=task_id, num_params=num_params, 
            can_expand_buffer=(replay_enabled and not buffer_is_full),
            deterministic=False
        )
        
        print(f"Selected action: {action_name} (ID: {action_id})")
        action_executed = self._execute_action(action_name)

        extra_reward_penalty = 0.0
        if "expand_layer" in action_name and not action_executed:
            extra_reward_penalty -= self.expand_layer_budget_penalty
    

        post_model_stats = compute_model_size(self.model)
        post_memory_mb = post_model_stats['total_mb'] + self.replay_buffer.get_memory_size()
        post_num_params = int(post_model_stats['num_params'])

        # Keep metrics consistent with architecture/memory actions that happen
        # between evaluation points.
        self.metrics.update_memory(post_memory_mb)
        self.metrics.update_num_parameters(post_num_params)

        next_metrics = {
            'accuracy': avg_acc,
            'forgetting': forgetting,
            'memory_mb': post_memory_mb,
            'compute_cost': compute_cost,
            'task_id': task_id,
            'num_params': post_num_params
        }

        self.rl_agent.update_from_transition(
            prev_metrics=prev_metrics,
            action_id=action_id,
            next_metrics=next_metrics,
            extra_reward_penalty=extra_reward_penalty
        )
        return action_name

    def _estimate_expand_layer_params_delta(self, layer_name: str) -> int:
        """
        Estimate parameter increase for one expand_layer action.
        Keeps the same eligibility criteria as ExpandableBottleneck.add_adapter().
        """
        if not hasattr(self.model, layer_name):
            return 0

        layer = getattr(self.model, layer_name)
        delta = 0

        for block in layer:
            if not (hasattr(block, 'conv1') and hasattr(block, 'conv3') and hasattr(block, 'stride')):
                continue

            in_channels = block.conv1.in_channels
            out_channels = block.conv3.out_channels
            stride = block.stride
            if isinstance(stride, tuple):
                stride = stride[0]

            if in_channels == out_channels and stride == 1:
                hidden = max(1, in_channels // 16)
                delta += (in_channels * hidden) + (hidden * in_channels)

        return int(delta)

    def _execute_action(self, action_name: str) -> bool:
        if action_name == "do_nothing":
            print("No action taken.")
            return True

        if "expand_layer" in action_name:
            layer = f"layer{action_name[-1]}"
            try:
                current_params = self.model.get_num_parameters()
                projected_delta = self._estimate_expand_layer_params_delta(layer)
                max_params = int(getattr(self.rl_agent.env, 'max_params', current_params))

                if projected_delta <= 0:
                    print(f"No eligible blocks to expand in {layer}.")
                    return False

                projected_params = current_params + projected_delta
                if projected_params > max_params:
                    print(
                        f"Skipping {layer} expansion: projected params "
                        f"{projected_params:,} would exceed limit {max_params:,}."
                    )
                    return False

                before_trainable = sum(
                    p.numel() for p in self.model.parameters() if p.requires_grad
                )
                self.model.expand_layer(layer)
                after_trainable = sum(
                    p.numel() for p in self.model.parameters() if p.requires_grad
                )
                if after_trainable != before_trainable:
                    self._refresh_optimizer_scheduler(reason=f"expanding {layer}")
                return True
            except Exception as e:
                print(f"Error expanding {layer}: {e}")
                return False

        if "freeze_layer" in action_name:
            layer = f"layer{action_name[-1]}"
            self.model.freeze_module(layer)
            self._refresh_optimizer_scheduler(reason=f"freezing {layer}")
            return True

        if action_name == "expand_buffer":
            if self.config.get('replay_buffer', {}).get('enabled', True):
                new_size = min(int(self.replay_buffer.current_max_size * 1.5), self.replay_buffer.max_size)
                self.replay_buffer.expand(new_size)
                return True
            return False

        if action_name == "distill_buffer":
            if self.config.get('replay_buffer', {}).get('enabled', True):
                # Use sample-based compression for distillation
                self.replay_buffer.distill(
                    self.model,
                    compression_ratio=0.9,
                    device=self.device
                )
                return True
            return False

        return False

    def _get_num_classes(self, dataloader: DataLoader) -> int:
        labels = set()
        for _, batch_labels in dataloader:
            labels.update(batch_labels.tolist())
            if len(labels) >= 100: break
        return len(labels)

    def save_checkpoint(self, path: str, task_id: int):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'task_id': task_id,
            'model_state_dict': self.model.state_dict(),
            'metrics': self.metrics,
            'config': self.config
        }, path)
        self.rl_agent.save(path.replace('.pt', '_rl.zip'))

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.metrics = checkpoint['metrics']
        rl_path = path.replace('.pt', '_rl.zip')
        if os.path.exists(rl_path):
            self.rl_agent.load(rl_path)


def create_trainer(config: Dict, model, rl_agent, replay_buffer, device='cuda', use_amca=False):
    return RLContinualLearner(
        model=model,
        rl_agent=rl_agent,
        replay_buffer=replay_buffer,
        config=config,
        device=device,
        use_amca=use_amca
    )
